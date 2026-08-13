"""Stable V2 task parser interface.

The preferred backend is the current `or_bridge` parser, imported lazily. The
rest of `or_loop` only receives V2 dataclasses from `core.ir`.
"""

import re
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ..core.ir import ConstraintIR, OrGroupIR, TaskIR
from .hard_logic_parser import parse_hard_logic
from .llm_constraint_parser import parse_with_llm, should_call_llm_parser
from .nl_regex_parser import parse_nl_constraints


ORACLE_KEYS = ("hard_logic", "hard_logic.py", "hard_logic_py", "hard_logic_nl")


def parse_task(
    query: Mapping[str, Any],
    backbone_llm: Any = None,
    oracle_translation: bool = False,
) -> TaskIR:
    query_dict = dict(query or {})
    planning_query = _without_oracle_fields(query_dict) if not oracle_translation else dict(query_dict)
    metadata: Dict[str, Any] = {
        "used_legacy_parser": False,
        "oracle_translation": bool(oracle_translation),
    }

    try:
        legacy_parser = _legacy_parse_query()
        legacy_task = legacy_parser(planning_query, backbone_llm=backbone_llm)
        task = _convert_legacy_task(legacy_task, planning_query)
        metadata["used_legacy_parser"] = True
        metadata.update(dict(task.metadata or {}))
        task.metadata = metadata
        return task
    except Exception as exc:
        metadata["parser_error"] = "{}: {}".format(type(exc).__name__, exc)
        task = _fallback_parse(planning_query, backbone_llm=backbone_llm, oracle_translation=oracle_translation)
        fallback_metadata = dict(task.metadata or {})
        fallback_metadata.update(metadata)
        task.metadata = fallback_metadata
        return task


def parse_query(query: Any, backbone_llm: Any = None, use_llm: bool = True) -> TaskIR:
    mapping = dict(query) if isinstance(query, Mapping) else {}
    return parse_task(mapping, backbone_llm=backbone_llm if use_llm else None, oracle_translation=bool(mapping.get("hard_logic_py")))


def parse_task_query(query: Any, backbone_llm: Any = None, use_llm: bool = True) -> TaskIR:
    return parse_query(query, backbone_llm=backbone_llm, use_llm=use_llm)


def _legacy_parse_query():
    from ...or_bridge.parser import parse_query as legacy_parse_query

    return legacy_parse_query


def _convert_legacy_task(legacy_task: Any, raw_query: Mapping[str, Any]) -> TaskIR:
    data = legacy_task.to_dict() if hasattr(legacy_task, "to_dict") else dict(getattr(legacy_task, "__dict__", {}) or {})
    constraints = [_convert_constraint(item) for item in data.get("constraints", []) or []]
    or_groups = [_convert_or_group(item) for item in data.get("or_groups", []) or []]
    metadata = dict(data.get("metadata") or {})
    hard_logic_raw = raw_query.get("hard_logic_py") or raw_query.get("hard_logic")
    hard_logic_constraints = parse_hard_logic(hard_logic_raw)
    exact_or_groups = _parse_exact_hard_logic_or_groups(hard_logic_raw)
    if exact_or_groups:
        before = len(or_groups)
        or_groups = [group for group in or_groups if not _is_hard_logic_result_list_or_group(group)]
        replaced = before - len(or_groups)
        _renumber_exact_hard_logic_or_groups(exact_or_groups, offset=len(or_groups))
        or_groups.extend(exact_or_groups)
        metadata["exact_hard_logic_or_groups_added"] = len(exact_or_groups)
        if replaced:
            metadata["legacy_hard_logic_or_groups_replaced"] = replaced
    if hard_logic_constraints:
        if or_groups:
            before = len(hard_logic_constraints)
            hard_logic_constraints = [
                constraint
                for constraint in hard_logic_constraints
                if not _is_global_result_list_constraint(constraint)
            ]
            removed = before - len(hard_logic_constraints)
            if removed:
                metadata["result_list_global_constraints_skipped"] = removed
        added = _extend_unique(constraints, hard_logic_constraints)
        if added:
            metadata["hard_logic_constraints_added"] = added
    postprocess_metadata = _postprocess_constraints(constraints, or_groups, raw_query)
    if postprocess_metadata:
        metadata["v2_postprocess"] = postprocess_metadata
    return TaskIR(
        uid=_clean(data.get("uid") or raw_query.get("uid") or raw_query.get("id") or raw_query.get("prob_idx")),
        days=max(1, _int(data.get("days", raw_query.get("days")), 1)),
        people_number=max(1, _int(data.get("people_number", raw_query.get("people_number")), 1)),
        start_city=_clean(data.get("start_city") or raw_query.get("start_city")),
        target_city=_clean(data.get("target_city") or raw_query.get("target_city")),
        nature_language=_clean(data.get("nature_language") or raw_query.get("nature_language") or raw_query.get("query")),
        constraints=constraints,
        or_groups=or_groups,
        raw_query=dict(raw_query),
        metadata=metadata,
    )


def _parse_exact_hard_logic_or_groups(hard_logic_raw: Any) -> List[OrGroupIR]:
    if hard_logic_raw in (None, ""):
        return []
    try:
        from ...or_bridge.parser import parse_hard_logic as parse_bridge_hard_logic

        _constraints, groups = parse_bridge_hard_logic(hard_logic_raw)
    except Exception:
        return []
    converted = [_convert_or_group(group) for group in groups or []]
    return [group for group in converted if _is_hard_logic_result_list_or_group(group)]


def _is_hard_logic_result_list_or_group(group: OrGroupIR) -> bool:
    source = str(getattr(group, "source", "") or "")
    text = "{}\n{}".format(getattr(group, "raw_text", "") or "", getattr(group, "text", "") or "")
    compact = re.sub(r"\s+", "", text)
    if "result_list.append(result)" in compact:
        return True
    return source == "hard_logic_py" and any(
        (getattr(constraint, "metadata", {}) or {}).get("or_group_id")
        for constraint in getattr(group, "constraints", []) or []
    )


def _renumber_exact_hard_logic_or_groups(groups: List[OrGroupIR], offset: int = 0) -> None:
    for index, group in enumerate(groups, start=1):
        old_id = str(group.id or "")
        new_id = "hard_logic_or_group_{}".format(offset + index)
        group.id = new_id
        group.metadata = {
            **dict(group.metadata or {}),
            "exact_hard_logic_or_group": True,
            "legacy_group_id": old_id,
        }
        for constraint in group.constraints or []:
            constraint.metadata = {
                **dict(constraint.metadata or {}),
                "or_group_id": new_id,
                "exact_hard_logic": True,
            }


def _convert_constraint(item: Any) -> ConstraintIR:
    data = item.to_dict() if hasattr(item, "to_dict") else dict(item or {})
    return ConstraintIR(
        kind=_clean(data.get("kind") or "unknown"),
        operator=_clean(data.get("operator") or "unknown"),
        value=data.get("value"),
        unit=data.get("unit"),
        scope=data.get("scope"),
        text=_clean(data.get("text")),
        raw_text=_clean(data.get("raw_text") or data.get("text")),
        source=_clean(data.get("source") or "legacy_or_bridge"),
        confidence=_float(data.get("confidence"), 0.0),
        day=data.get("day"),
        metadata=dict(data.get("metadata") or {}),
    )


def _convert_or_group(item: Any) -> OrGroupIR:
    data = item.to_dict() if hasattr(item, "to_dict") else dict(item or {})
    return OrGroupIR(
        id=_clean(data.get("id")),
        constraints=[_convert_constraint(constraint) for constraint in data.get("constraints", []) or []],
        operator=_clean(data.get("operator") or "require_any"),
        text=_clean(data.get("text")),
        raw_text=_clean(data.get("raw_text") or data.get("text")),
        source=_clean(data.get("source") or "legacy_or_bridge"),
        confidence=_float(data.get("confidence"), 0.0),
        metadata=dict(data.get("metadata") or {}),
    )


def _fallback_parse(
    query: Mapping[str, Any],
    backbone_llm: Any = None,
    oracle_translation: bool = False,
) -> TaskIR:
    text = _clean(_first(query, "nature_language", "natural_language", "query", "text", "prompt"))
    constraints = []
    if oracle_translation and query.get("hard_logic_py"):
        constraints.extend(parse_hard_logic(query.get("hard_logic_py")))
    constraints.extend(parse_nl_constraints(text))
    if not constraints and _looks_like_requirement(text):
        constraints.append(
            ConstraintIR(
                kind="unknown",
                operator="unknown",
                value=text,
                text=text,
                raw_text=text,
                source="fallback_parser",
                confidence=0.2,
            )
        )
    if should_call_llm_parser(text, constraints):
        llm_constraints, llm_metadata = parse_with_llm(query, backbone_llm, constraints)
        constraints.extend(llm_constraints)
    else:
        llm_metadata = {"called": False, "reason": "regex_confident_or_empty"}

    return TaskIR(
        uid=_clean(_first(query, "uid", "id", "query_id", "prob_idx")),
        days=max(1, _int(_first(query, "days", "day_count"), _parse_days(text))),
        people_number=max(1, _int(_first(query, "people_number", "people", "travellers", "travelers"), 1)),
        start_city=_clean(_first(query, "start_city", "origin_city", "departure_city")),
        target_city=_clean(_first(query, "target_city", "destination_city", "city")),
        nature_language=text,
        constraints=constraints,
        raw_query=dict(query),
        metadata={"parser": "fallback", "llm_constraint_parser": llm_metadata},
    )


def _without_oracle_fields(query: Mapping[str, Any]) -> Dict[str, Any]:
    result = dict(query or {})
    for key in ORACLE_KEYS:
        result.pop(key, None)
    return result


def _postprocess_constraints(
    constraints: List[ConstraintIR],
    or_groups: List[OrGroupIR],
    raw_query: Mapping[str, Any],
) -> Dict[str, Any]:
    changes: List[Dict[str, Any]] = []
    _sanitize_constraint_list(constraints, changes)
    for group in or_groups:
        _sanitize_constraint_list(group.constraints, changes)
    text = _clean(_first(raw_query, "nature_language", "natural_language", "query", "text", "prompt"))
    if or_groups and _should_flatten_local_list_or_groups(text):
        flattened = _flatten_or_groups_to_global(constraints, or_groups)
        if flattened:
            changes.append({"action": "flatten_local_list_or_group", "count": flattened})
    if or_groups:
        flattened = _flatten_plain_entity_list_or_groups(constraints, or_groups)
        if flattened:
            changes.append({"action": "flatten_plain_entity_list_or_group", "count": flattened})
    if or_groups:
        removed = _remove_or_group_constraints_from_global(constraints)
        if removed:
            changes.append({"action": "remove_or_group_constraints_from_global", "count": removed})
        removed = _remove_global_result_list_constraints(constraints)
        if removed:
            changes.append({"action": "remove_global_result_list_constraints", "count": removed})

    if not or_groups:
        inferred = _infer_nl_constraints(text)
        added_global = _extend_unique(constraints, inferred)
        if added_global:
            changes.append({"action": "add_inferred_constraints", "count": added_global})

    added_group = 0
    for group in or_groups:
        group_text = group.text or group.raw_text
        if not group_text:
            continue
        added_group += _extend_unique(group.constraints, _infer_nl_constraints(group_text))
    if added_group:
        changes.append({"action": "add_inferred_or_group_constraints", "count": added_group})

    if not or_groups:
        inferred_or_groups = _infer_numbered_or_groups(text)
        if inferred_or_groups:
            removed_global = _remove_constraints_covered_by_or_groups(constraints, inferred_or_groups)
            or_groups.extend(inferred_or_groups)
            changes.append(
                {
                    "action": "infer_numbered_or_group",
                    "count": len(inferred_or_groups),
                    "removed_global_constraints": removed_global,
                }
            )

    removed_redundant = 0
    removed_redundant += _drop_redundant_or_require_any(constraints)
    for group in or_groups:
        removed_redundant += _drop_redundant_or_require_any(group.constraints)
    if removed_redundant:
        changes.append({"action": "drop_redundant_or_require_any_subset", "count": removed_redundant})

    removed_subset = _drop_redundant_subset_constraints(constraints)
    if removed_subset:
        changes.append({"action": "drop_redundant_subset_constraints", "count": removed_subset})
    for group in or_groups:
        removed_subset = _drop_redundant_subset_constraints(group.constraints)
        if removed_subset:
            changes.append({"action": "drop_redundant_subset_constraints_in_group", "count": removed_subset})

    _sanitize_constraint_list(constraints, changes)
    for group in or_groups:
        _sanitize_constraint_list(group.constraints, changes)

    removed_split = _drop_time_window_split_attraction_names(constraints)
    if removed_split:
        changes.append({"action": "drop_split_time_window_attraction_names", "count": removed_split})
    removed_combined = _drop_redundant_combined_name_constraints(constraints)
    if removed_combined:
        changes.append({"action": "drop_redundant_combined_name_constraints", "count": removed_combined})
    removed_partial = _drop_redundant_partial_name_constraints(constraints)
    if removed_partial:
        changes.append({"action": "drop_redundant_partial_name_constraints", "count": removed_partial})
    for group in or_groups:
        removed_split = _drop_time_window_split_attraction_names(group.constraints)
        if removed_split:
            changes.append({"action": "drop_split_time_window_attraction_names_in_group", "count": removed_split})
        removed_combined = _drop_redundant_combined_name_constraints(group.constraints)
        if removed_combined:
            changes.append({"action": "drop_redundant_combined_name_constraints_in_group", "count": removed_combined})
        removed_partial = _drop_redundant_partial_name_constraints(group.constraints)
        if removed_partial:
            changes.append({"action": "drop_redundant_partial_name_constraints_in_group", "count": removed_partial})

    _dedupe_constraint_list(constraints)
    for group in or_groups:
        _dedupe_constraint_list(group.constraints)
    return {"changes": changes} if changes else {}


def _sanitize_constraint_list(items: List[ConstraintIR], changes: List[Dict[str, Any]]) -> None:
    sanitized: List[ConstraintIR] = []
    for constraint in items:
        repaired = _repair_hard_logic_set_values(constraint)
        if repaired is not constraint:
            changes.append({"action": "repair_hard_logic_set_values", "kind": constraint.kind})
            constraint = repaired
        free_budget = _free_attraction_budget_constraint(constraint)
        if free_budget is not None:
            changes.append({"action": "convert_free_attraction_type_to_budget", "kind": constraint.kind})
            constraint = free_budget
        repaired_budget = _repair_budget_constraint_kind(constraint)
        if repaired_budget is not constraint:
            changes.append({"action": "repair_budget_constraint_kind", "from": constraint.kind, "to": repaired_budget.kind})
            constraint = repaired_budget
        text = constraint.text or constraint.raw_text
        operator = str(constraint.operator or "")
        kind = str(constraint.kind or "")
        if kind == "unknown" and constraint.value in (None, "", []):
            changes.append({"action": "drop_empty_unknown_constraint", "kind": kind, "text": text[:120]})
            continue
        if _is_spurious_restaurant_cuisine(constraint):
            changes.append({"action": "drop_spurious_restaurant_cuisine", "kind": kind, "text": text[:120]})
            continue
        if _is_spurious_restaurant_name_type_constraint(constraint):
            changes.append({"action": "drop_spurious_restaurant_name_type_constraint", "kind": kind, "text": text[:120]})
            continue
        if _is_spurious_attraction_name_type_constraint(constraint):
            changes.append({"action": "drop_spurious_attraction_name_type_constraint", "kind": kind, "text": text[:120]})
            continue
        if _is_spurious_hotel_name_feature_constraint(constraint):
            changes.append({"action": "drop_spurious_hotel_name_feature_constraint", "kind": kind, "text": text[:120]})
            continue
        if _is_spurious_family_room_hotel_type(constraint):
            changes.append({"action": "drop_spurious_room_type_from_hotel_type", "kind": kind, "text": text[:120]})
            continue
        if _is_spurious_intercity_forbid_from_positive_return(constraint):
            changes.append({"action": "drop_spurious_intercity_forbid_from_positive_return", "kind": kind, "text": text[:120]})
            continue
        positive_repair = _repair_false_forbid_from_later_positive_entity(constraint)
        if positive_repair is not constraint:
            changes.append({"action": "repair_false_forbid_from_later_positive_entity", "kind": kind, "text": text[:120]})
            constraint = positive_repair
            operator = str(constraint.operator or "")
            kind = str(constraint.kind or "")
        if (
            operator in {"require_any", "require_all"}
            and not (dict(constraint.metadata or {}).get("v2_repaired_from_operator"))
            and _is_negative_constraint_context(text, constraint)
            and _negative_convertible_kind(kind)
        ):
            value = constraint.value
            if kind in {"hotel_name", "restaurant_name", "attraction_name"}:
                split_names = _split_entity_names(_strip_entity_list_prefix(_strip_trailing_connectors(text)))
                if split_names:
                    value = split_names
            replacement = ConstraintIR(
                kind=kind,
                operator="forbid_any",
                value=value,
                unit=constraint.unit,
                scope=constraint.scope,
                text=constraint.text,
                raw_text=constraint.raw_text,
                source=constraint.source,
                confidence=constraint.confidence,
                day=constraint.day,
                metadata={**dict(constraint.metadata or {}), "v2_converted_from_operator": operator},
            )
            if _has_equivalent_forbid(items, replacement):
                changes.append({"action": "drop_positive_duplicate_in_negative_context", "kind": kind, "text": text[:120]})
                continue
            changes.append({"action": "convert_negative_requirement_to_forbid", "kind": kind, "text": text[:120]})
            _split_embedded_entity_names(replacement, changes)
            _canonicalize_constraint_values(replacement, changes)
            if _is_spurious_intercity_forbid_from_positive_return(replacement):
                changes.append({"action": "drop_spurious_intercity_forbid_from_positive_return", "kind": kind, "text": text[:120]})
                continue
            if _constraint_has_only_spurious_entity_values(replacement):
                changes.append({"action": "drop_spurious_entity_after_negative_conversion", "kind": kind, "text": text[:120]})
                continue
            sanitized.append(replacement)
            continue
        if _is_spurious_capitalized_park_type(constraint):
            changes.append({"action": "drop_spurious_capitalized_park_type", "kind": kind, "text": text[:120]})
            continue
        _split_embedded_entity_names(constraint, changes)
        _canonicalize_constraint_values(constraint, changes)
        sanitized.append(constraint)
    items[:] = sanitized


def _repair_hard_logic_set_values(constraint: ConstraintIR) -> ConstraintIR:
    if str(constraint.source or "") != "hard_logic_py":
        return constraint
    if constraint.kind not in {"restaurant_name", "attraction_name", "hotel_name", "restaurant_cuisine", "attraction_type", "hotel_feature"}:
        return constraint
    text = constraint.raw_text or constraint.text
    parsed = [item for item in parse_hard_logic(text) if item.kind == constraint.kind]
    if not parsed:
        return constraint
    repaired = parsed[0]
    if not isinstance(repaired.value, list) or repaired.value == constraint.value:
        return constraint
    return ConstraintIR(
        kind=constraint.kind,
        operator=repaired.operator or constraint.operator,
        value=repaired.value,
        unit=constraint.unit,
        scope=constraint.scope,
        text=constraint.text,
        raw_text=constraint.raw_text,
        source=constraint.source,
        confidence=max(float(constraint.confidence or 0.0), float(repaired.confidence or 0.0)),
        day=constraint.day,
        metadata=dict(constraint.metadata or {}),
    )


def _free_attraction_budget_constraint(constraint: ConstraintIR) -> Optional[ConstraintIR]:
    if _is_exact_hard_logic_constraint(constraint):
        return None
    if str(constraint.kind or "") != "attraction_type":
        return None
    values = {_normal_value(value) for value in _as_list(constraint.value)}
    text = "{} {}".format(constraint.text or "", constraint.raw_text or "").casefold()
    if "free" not in values and "freeattractions" not in values and "free attractions" not in text:
        return None
    if not re.search(r"\bfree\s+attractions?\b", text):
        return None
    return ConstraintIR(
        kind="budget_attraction",
        operator="leq",
        value=0.0,
        unit="CNY",
        scope=constraint.scope,
        text=constraint.text,
        raw_text=constraint.raw_text,
        source=constraint.source or "v2_parser_postprocess",
        confidence=max(float(constraint.confidence or 0.0), 0.9),
        day=constraint.day,
        metadata={**dict(constraint.metadata or {}), "v2_converted_from_kind": "attraction_type"},
    )


def _repair_budget_constraint_kind(constraint: ConstraintIR) -> ConstraintIR:
    kind = str(constraint.kind or "")
    if kind not in {"innercity_budget", "budget_intercity", "budget_total"}:
        return constraint
    if _is_exact_hard_logic_constraint(constraint):
        return constraint
    text = "{} {}".format(constraint.text or "", constraint.raw_text or "")
    lowered = text.casefold()
    target_kind = kind
    if re.search(
        r"\b(?:total|overall)\s+(?:activity|activities)(?:\s+and|\s*\+)\s+"
        r"(?:intra[-\s]?city|inner[-\s]?city|in[-\s]?city|city|local)\s+"
        r"transport(?:ation)?\s+cost\b",
        lowered,
    ):
        # The released Phase 2 wording denotes all activity costs plus local
        # transports (the official ``total_cost`` expression), not transport
        # cost alone merely because it contains “in-city transportation”.
        target_kind = "budget_total"
    elif re.search(r"\b(?:cross[-\s]?city|inter[-\s]?city|between\s+cities|city[-\s]?to[-\s]?city)\b", lowered):
        target_kind = "budget_intercity"
    elif re.search(
        r"\b(?:intra[-\s]?city|inner[-\s]?city|within\s+the\s+city|travel\s+within\s+the\s+city|"
        r"transportation\s+within\s+the\s+city|city\s+transportation|getting\s+around\s+the\s+city|local\s+transport(?:ation)?)\b",
        lowered,
    ):
        target_kind = "innercity_budget"
    elif re.search(r"\b(?:total|overall|whole\s+trip|trip|travel)\s+(?:travel\s+)?budget\b", lowered):
        target_kind = "budget_total"
    if target_kind == kind:
        return constraint
    return ConstraintIR(
        kind=target_kind,
        operator=constraint.operator,
        value=constraint.value,
        unit=constraint.unit,
        scope=constraint.scope,
        text=constraint.text,
        raw_text=constraint.raw_text,
        source=constraint.source,
        confidence=constraint.confidence,
        day=constraint.day,
        metadata={**dict(constraint.metadata or {}), "v2_repaired_from_kind": kind},
    )


def _canonicalize_constraint_values(constraint: ConstraintIR, changes: List[Dict[str, Any]]) -> None:
    kind = str(constraint.kind or "")
    if kind == "hotel_near_poi" and isinstance(constraint.value, Mapping):
        if _is_exact_hard_logic_constraint(constraint):
            return
        before = _normal_value(constraint.value)
        value = dict(constraint.value)
        if value.get("poi"):
            value["poi"] = re.sub(r"^(?:the|a|an)\s+", "", _clean_name(value.get("poi")), flags=re.IGNORECASE)
        constraint.value = value
        if before != _normal_value(constraint.value):
            changes.append({"action": "canonicalize_hotel_near_poi", "kind": kind, "value": value})
        return
    if kind == "visit_time_window" and isinstance(constraint.value, Mapping):
        if _is_exact_hard_logic_constraint(constraint):
            return
        before = _normal_value(constraint.value)
        value = dict(constraint.value)
        for key in ("poi", "target", "name"):
            if value.get(key):
                value[key] = _canonical_time_window_target(value.get(key))
        constraint.value = value
        if before != _normal_value(constraint.value):
            changes.append({"action": "canonicalize_visit_time_window_target", "kind": kind, "value": value})
        return
    if kind not in {"hotel_feature", "restaurant_cuisine", "attraction_type"}:
        return
    raw_values = _as_list(constraint.value)
    if not raw_values:
        return
    if kind == "hotel_feature":
        values = [_canonical_hotel_feature(str(value)) for value in raw_values]
    elif kind == "restaurant_cuisine":
        values = [_clean_cuisine_value(str(value)) for value in raw_values]
    else:
        values = [_canonical_attraction_type_value(str(value)) for value in raw_values]
        context = "{} {}".format(constraint.text or "", constraint.raw_text or "")
        if re.search(r"\bamusement\s+parks?\s*/\s*sports?\s+entertainment\b", context, flags=re.IGNORECASE):
            values = [
                "Amusement Park/Sports Entertainment" if _norm_type_text(value) == _norm_type_text("park") else value
                for value in values
            ]
    values = [value for value in values if value]
    if kind == "attraction_type":
        values = _prune_redundant_attraction_type_values(values)
    if not values:
        return
    before = _normal_value(constraint.value)
    constraint.value = values
    after = _normal_value(constraint.value)
    if before != after:
        changes.append({"action": "canonicalize_constraint_values", "kind": kind, "value": values[:4]})


def _is_exact_hard_logic_constraint(constraint: ConstraintIR) -> bool:
    metadata = dict(getattr(constraint, "metadata", {}) or {})
    return str(getattr(constraint, "source", "") or "") == "hard_logic_py" or bool(metadata.get("exact_hard_logic"))


def _constraint_has_only_spurious_entity_values(constraint: ConstraintIR) -> bool:
    if constraint.kind not in {"hotel_name", "restaurant_name", "attraction_name"}:
        return False
    values = [str(value).strip() for value in _as_list(constraint.value) if str(value).strip()]
    return bool(values) and all(_looks_like_spurious_entity_tail(value) for value in values)


def _repair_false_forbid_from_later_positive_entity(constraint: ConstraintIR) -> ConstraintIR:
    kind = str(constraint.kind or "")
    if kind not in {"attraction_name", "restaurant_name", "hotel_name"} or str(constraint.operator or "") != "forbid_any":
        return constraint
    text = (constraint.text or constraint.raw_text or "").casefold()
    values = [str(value).strip() for value in _as_list(constraint.value) if str(value).strip()]
    if not text or not values:
        return constraint
    verb = {"attraction_name": r"visit", "restaurant_name": r"(?:try|dine\s+at|eat\s+at)", "hotel_name": r"stay\s+at"}[kind]
    positive = re.compile(r"\b(?:want|wish|hope|prefer|would\s+like)\s+to\s+{}\b".format(verb), flags=re.IGNORECASE)
    negative = re.compile(r"\b(?:do\s+not|don't|dont|avoid|not\s+want)\b", flags=re.IGNORECASE)
    repaired_values: List[str] = []
    for value in values:
        position = text.find(value.casefold())
        if position < 0:
            return constraint
        before = text[:position]
        positives = list(positive.finditer(before))
        if not positives:
            return constraint
        negatives = list(negative.finditer(before))
        if negatives:
            last_negative = negatives[-1]
            last_positive = positives[-1]
            if last_negative.start() > last_positive.start():
                return constraint
            bridge = before[last_negative.start() : last_positive.start()]
            if not re.search(r"(?:[.;,]|\band\b)", bridge, flags=re.IGNORECASE):
                return constraint
        repaired_values.append(value)
    return ConstraintIR(
        kind=kind,
        operator="require_all",
        value=repaired_values,
        unit=constraint.unit,
        scope=constraint.scope,
        text=constraint.text,
        raw_text=constraint.raw_text,
        source=constraint.source,
        confidence=constraint.confidence,
        day=constraint.day,
        metadata={**dict(constraint.metadata or {}), "v2_repaired_from_operator": "forbid_any"},
    )


def _split_embedded_entity_names(constraint: ConstraintIR, changes: List[Dict[str, Any]]) -> None:
    kind = str(constraint.kind or "")
    if kind not in {"restaurant_name", "attraction_name", "hotel_name"}:
        return
    raw_values = [str(value).strip() for value in _as_list(constraint.value) if str(value).strip()]
    if not raw_values:
        return
    if str(constraint.source or "") == "hard_logic_py":
        values = [_clean_name(value) for value in raw_values]
        values = [value for value in values if value]
        if values != raw_values:
            constraint.value = values
            changes.append({"action": "clean_hard_logic_entity_names", "kind": kind, "value": values[:4]})
        return
    values: List[str] = []
    changed = False
    for value in raw_values:
        if _should_split_embedded_entity_value(value):
            parts = _split_entity_names(value)
            if len(parts) > 1:
                values.extend(parts)
                changed = True
                continue
        cleaned_value = _clean_name(value)
        if cleaned_value != value:
            changed = True
        values.append(cleaned_value)
    filtered_values = [value for value in values if not _looks_like_spurious_entity_tail(value)]
    if filtered_values != values:
        values = filtered_values
        changed = True
    if kind in {"hotel_name", "restaurant_name"} and not (str(constraint.source or "") == "hard_logic_py" and len(values) > 1):
        merged_values = _merge_comma_entity_fragments(values)
        if merged_values != values:
            values = merged_values
            changed = True
        merged_values = _merge_and_entity_fragments(values)
        if merged_values != values:
            values = merged_values
            changed = True
    if changed:
        constraint.value = values
        changes.append({"action": "split_embedded_entity_names", "kind": kind, "value": values[:4]})


def _should_split_embedded_entity_value(value: str) -> bool:
    text = str(value or "").strip()
    lowered = text.casefold()
    if not text:
        return False
    if " and " not in lowered and "," not in text:
        return False
    if lowered in {"bakery and desserts"}:
        return False
    if re.search(r"\bmuseum\s+of\s+\w+\s+and\s+\w+\b", lowered):
        return False
    if "," in text and text.count(",") == 1 and not re.search(r"\s+(?:and|or)\s+", text, flags=re.IGNORECASE):
        return False
    return bool(re.search(r"\s+and\s+", text, flags=re.IGNORECASE) or re.search(r",\s*(?:and\s+)?", text))


def _drop_redundant_or_require_any(items: List[ConstraintIR]) -> int:
    require_all_by_kind: Dict[str, List[set[str]]] = {}
    for constraint in items:
        if str(constraint.operator or "") != "require_all":
            continue
        if constraint.kind not in {"attraction_type", "restaurant_cuisine", "hotel_feature"}:
            continue
        values = {_normal_value(value) for value in _as_list(constraint.value)}
        if values:
            require_all_by_kind.setdefault(constraint.kind, []).append(values)
    if not require_all_by_kind:
        return 0
    kept: List[ConstraintIR] = []
    removed = 0
    for constraint in items:
        if str(constraint.operator or "") != "require_any" or constraint.kind not in require_all_by_kind:
            kept.append(constraint)
            continue
        values = {_normal_value(value) for value in _as_list(constraint.value)}
        if values and any(values <= all_values for all_values in require_all_by_kind.get(constraint.kind, [])):
            removed += 1
            continue
        kept.append(constraint)
    items[:] = kept
    return removed


def _drop_redundant_subset_constraints(items: List[ConstraintIR]) -> int:
    allowed = {"hotel_feature", "restaurant_cuisine", "attraction_type"}
    kept: List[ConstraintIR] = []
    removed = 0
    for constraint in items:
        kind = str(constraint.kind or "")
        if _is_redundant_intercity_require_any(constraint, items):
            removed += 1
            continue
        if kind not in allowed or str(constraint.source or "") == "hard_logic_py":
            kept.append(constraint)
            continue
        values = {_normal_value(value) for value in _as_list(constraint.value)}
        if not values:
            kept.append(constraint)
            continue
        redundant = False
        for other in items:
            if other is constraint:
                continue
            if str(other.kind or "") != kind or str(other.operator or "") != str(constraint.operator or ""):
                continue
            other_values = {_normal_value(value) for value in _as_list(other.value)}
            if values and values < other_values:
                redundant = True
                break
        if redundant:
            removed += 1
            continue
        kept.append(constraint)
    items[:] = kept
    return removed


def _is_redundant_intercity_require_any(constraint: ConstraintIR, items: List[ConstraintIR]) -> bool:
    if constraint.kind != "intercity_mode" or str(constraint.operator or "") != "require_any":
        return False
    if not isinstance(constraint.value, Mapping):
        return False
    requested = {str(key): str(value) for key, value in constraint.value.items()}
    if not requested:
        return False
    for other in items:
        if other is constraint or other.kind != "intercity_mode" or str(other.operator or "") != "require_all":
            continue
        if not isinstance(other.value, Mapping):
            continue
        other_values = {str(key): str(value) for key, value in other.value.items()}
        if requested.items() <= other_values.items():
            return True
    return False


def _remove_or_group_constraints_from_global(items: List[ConstraintIR]) -> int:
    before = len(items)
    items[:] = [item for item in items if not (item.metadata or {}).get("or_group_id")]
    return before - len(items)


def _remove_global_result_list_constraints(items: List[ConstraintIR]) -> int:
    before = len(items)
    items[:] = [item for item in items if not _is_global_result_list_constraint(item)]
    return before - len(items)


def _is_global_result_list_constraint(constraint: ConstraintIR) -> bool:
    if (constraint.metadata or {}).get("or_group_id"):
        return False
    if str(constraint.source or "") != "hard_logic_py":
        return False
    text = "{}\n{}".format(constraint.raw_text or "", constraint.text or "")
    compact = re.sub(r"\s+", "", text)
    return "result_list=[]" in compact and "result_list.append(result)" in compact


def _drop_time_window_split_attraction_names(items: List[ConstraintIR]) -> int:
    window_names = []
    for constraint in items:
        if constraint.kind != "visit_time_window" or not isinstance(constraint.value, Mapping):
            continue
        name = constraint.value.get("poi") or constraint.value.get("target") or constraint.value.get("name")
        if name:
            window_names.append(str(name))
    if not window_names:
        return 0
    kept = []
    removed = 0
    for constraint in items:
        if constraint.kind != "attraction_name" or constraint.operator != "require_all":
            kept.append(constraint)
            continue
        values = [str(value) for value in _as_list(constraint.value) if str(value or "").strip()]
        if values and any(_all_values_are_parts_of_name(values, window_name) for window_name in window_names):
            removed += 1
            continue
        kept.append(constraint)
    items[:] = kept
    return removed


def _drop_redundant_combined_name_constraints(items: List[ConstraintIR]) -> int:
    exact_by_kind: Dict[str, set[str]] = {}
    for constraint in items:
        if constraint.kind not in {"restaurant_name", "attraction_name", "hotel_name"}:
            continue
        if str(constraint.source or "") != "hard_logic_py":
            continue
        values = [str(value).strip() for value in _as_list(constraint.value) if str(value).strip()]
        atomic = [value for value in values if "," not in value]
        if atomic:
            exact_by_kind.setdefault(str(constraint.kind), set()).update(_normal_value(value) for value in atomic)
    if not exact_by_kind:
        return 0

    kept: List[ConstraintIR] = []
    removed = 0
    for constraint in items:
        kind = str(constraint.kind or "")
        if kind not in exact_by_kind or str(constraint.source or "") == "hard_logic_py":
            kept.append(constraint)
            continue
        values = [str(value).strip() for value in _as_list(constraint.value) if str(value).strip()]
        if not values or not any("," in value for value in values):
            kept.append(constraint)
            continue
        pieces: List[str] = []
        for value in values:
            split = _split_entity_names(value)
            if len(split) == 1 and split[0] == value and "," in value:
                split = [_clean_name(part) for part in re.split(r"\s*,\s*", value) if _clean_name(part)]
            pieces.extend(split)
        piece_keys = {_normal_value(piece) for piece in pieces if piece}
        if piece_keys and piece_keys <= exact_by_kind[kind]:
            removed += 1
            continue
        kept.append(constraint)
    items[:] = kept
    return removed


def _drop_redundant_partial_name_constraints(items: List[ConstraintIR]) -> int:
    exact_by_kind: Dict[str, List[str]] = {}
    for constraint in items:
        if constraint.kind not in {"restaurant_name", "attraction_name", "hotel_name"}:
            continue
        if str(constraint.source or "") != "hard_logic_py":
            continue
        exact_by_kind.setdefault(str(constraint.kind), []).extend(
            str(value).strip() for value in _as_list(constraint.value) if str(value).strip()
        )
    if not exact_by_kind:
        exact_by_kind = {}

    kept: List[ConstraintIR] = []
    removed = 0
    for constraint in items:
        kind = str(constraint.kind or "")
        if kind not in {"restaurant_name", "attraction_name", "hotel_name"} or str(constraint.source or "") == "hard_logic_py":
            kept.append(constraint)
            continue
        values = [str(value).strip() for value in _as_list(constraint.value) if str(value).strip()]
        if values and kind in exact_by_kind and all(_covered_by_hard_logic_name(value, exact_by_kind[kind]) for value in values):
            removed += 1
            continue
        redundant_peer = False
        for other in items:
            if other is constraint:
                continue
            if str(other.kind or "") != kind or str(other.operator or "") != str(constraint.operator or ""):
                continue
            other_values = [str(value).strip() for value in _as_list(other.value) if str(value).strip()]
            if _same_entity_value_set(values, other_values):
                continue
            if values and other_values and all(_covered_by_hard_logic_name(value, other_values) for value in values):
                redundant_peer = True
                break
        if redundant_peer:
            removed += 1
            continue
        kept.append(constraint)
    items[:] = kept
    return removed


def _same_entity_value_set(left: List[str], right: List[str]) -> bool:
    return {_compact_name(value) for value in left if _compact_name(value)} == {
        _compact_name(value) for value in right if _compact_name(value)
    }


def _covered_by_hard_logic_name(value: str, hard_values: List[str]) -> bool:
    key = _compact_name(_strip_leading_article(value))
    if not key:
        return False
    for hard_value in hard_values:
        hard_key = _compact_name(_strip_leading_article(hard_value))
        if key == hard_key:
            return True
        if len(key) >= 6 and (hard_key.startswith(key) or key in hard_key):
            return True
    return False


def _all_values_are_parts_of_name(values: List[str], name: str) -> bool:
    name_norm = _compact_name(name)
    if not name_norm:
        return False
    return all(_compact_name(value) and _compact_name(value) in name_norm for value in values)


def _compact_name(value: Any) -> str:
    return "".join(ch for ch in str(value or "").casefold() if ch.isalnum())


def _flatten_or_groups_to_global(constraints: List[ConstraintIR], or_groups: List[OrGroupIR]) -> int:
    count = 0
    for constraint in constraints:
        metadata = dict(constraint.metadata or {})
        if not metadata.get("or_group_id"):
            continue
        metadata.pop("or_group_id", None)
        metadata.pop("or_index", None)
        metadata["v2_flattened_from_local_list_or_group"] = True
        constraint.metadata = metadata
        count += 1
    or_groups[:] = []
    return count


def _flatten_plain_entity_list_or_groups(constraints: List[ConstraintIR], or_groups: List[OrGroupIR]) -> int:
    kept: List[OrGroupIR] = []
    moved = 0
    for group in or_groups:
        if not _is_plain_entity_list_group(group):
            kept.append(group)
            continue
        additions: List[ConstraintIR] = []
        for constraint in group.constraints or []:
            metadata = dict(constraint.metadata or {})
            metadata.pop("or_group_id", None)
            metadata.pop("or_index", None)
            metadata["v2_flattened_plain_entity_list"] = True
            operator = str(constraint.operator or "")
            if operator == "require_any" and _plain_list_requires_all(group.text or group.raw_text, constraint.value):
                operator = "require_all"
            additions.append(
                ConstraintIR(
                    kind=constraint.kind,
                    operator=operator,
                    value=constraint.value,
                    unit=constraint.unit,
                    scope=constraint.scope,
                    text=constraint.text,
                    raw_text=constraint.raw_text,
                    source=constraint.source,
                    confidence=constraint.confidence,
                    day=constraint.day,
                    metadata=metadata,
                )
            )
        moved += _extend_unique(constraints, additions)
    or_groups[:] = kept
    return moved


def _is_plain_entity_list_group(group: OrGroupIR) -> bool:
    constraints = list(group.constraints or [])
    if not constraints:
        return False
    text = _clean(group.text or group.raw_text)
    lowered = text.casefold()
    if re.search(r"\b(?:one\s+of|any\s+one|at\s+least\s+one|either|satisfy\s+(?:any|one)|meet\s+(?:any|one))\b", lowered):
        return False
    if re.search(r"\bor\b", lowered) and not re.search(r"\bdo\s+not\b|\bdon't\b|\bdont\b|\bavoid\b", lowered):
        return False
    allowed = {
        "attraction_name",
        "restaurant_name",
        "hotel_name",
        "attraction_type",
        "restaurant_cuisine",
        "hotel_feature",
    }
    if any(str(constraint.kind or "") not in allowed for constraint in constraints):
        return False
    return any(len(_as_list(constraint.value)) > 1 for constraint in constraints)


def _plain_list_requires_all(text: str, value: Any) -> bool:
    lowered = str(text or "").casefold()
    if re.search(r"\b(?:one\s+of|any\s+one|at\s+least\s+one|either)\b", lowered):
        return False
    if re.search(r"\bor\b", lowered) and not re.search(r"\bdo\s+not\b|\bdon't\b|\bdont\b|\bavoid\b", lowered):
        return False
    return len(_as_list(value)) > 1


def _should_flatten_local_list_or_groups(text: str) -> bool:
    lowered = _clean(text).casefold()
    if not lowered:
        return False
    global_markers = (
        "meet any one of the following",
        "meet at least one of the following",
        "satisfy either",
        "satisfy at least one",
        "satisfy any one",
        "satisfy any of",
        "either of the following",
        "any one of the following",
        "require any one of the following",
        "requirements (any one of the following)",
        "at least one of the following requirements",
        "any one of the following requirements",
    )
    if any(marker in lowered for marker in global_markers):
        return False
    return bool(
        re.search(
            r"\bone\s+of\s+the\s+following\s+(?:hotel|restaurant|attraction|accommodation)s?\s*(?:types?|names?)?\b",
            lowered,
        )
    )


def _infer_numbered_or_groups(text: str) -> List[OrGroupIR]:
    if not _has_numbered_or_marker(text):
        return []
    clauses = _numbered_condition_clauses(text)
    if len(clauses) < 2:
        return []
    group_id = "v2_inferred_or_group_1"
    constraints: List[ConstraintIR] = []
    branch_count = 0
    for index, clause in enumerate(clauses, start=1):
        parsed = _infer_nl_constraints(clause)
        parsed = [constraint for constraint in parsed if constraint.kind != "unknown"]
        if not parsed:
            continue
        branch_count += 1
        for constraint in parsed:
            constraint.metadata = {
                **dict(constraint.metadata or {}),
                "or_group_id": group_id,
                "or_index": index,
                "v2_inferred_numbered_or": True,
            }
        constraints.extend(parsed)
    if branch_count < 2 or not constraints:
        return []
    return [
        OrGroupIR(
            id=group_id,
            constraints=constraints,
            operator="require_any",
            text=" ".join(clauses),
            raw_text=str(text or ""),
            source="v2_parser_postprocess",
            confidence=min([float(constraint.confidence or 0.75) for constraint in constraints] or [0.75]),
            metadata={"v2_inferred_numbered_or": True, "branch_count": branch_count},
        )
    ]


def _has_numbered_or_marker(text: str) -> bool:
    lowered = str(text or "").casefold()
    return bool(
        re.search(
            r"\b(?:any\s+one|at\s+least\s+one|one\s+of\s+the\s+following|either|following\s+conditions?\s+must\s+be\s+satisfied|conditions?\s+must\s+be\s+met)\b",
            lowered,
        )
    )


def _numbered_condition_clauses(text: str) -> List[str]:
    source = str(text or "")
    matches = list(re.finditer(r"(?:^|[\n;]|\s)(\d+)\.\s+(?=[A-Z\"'])", source))
    if len(matches) < 2:
        return []
    clauses: List[str] = []
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(source)
        clause = source[start:end].strip(" ;\n\t")
        if clause:
            clauses.append(clause)
    return clauses


def _remove_constraints_covered_by_or_groups(constraints: List[ConstraintIR], groups: List[OrGroupIR]) -> int:
    group_keys = {_constraint_loose_key(constraint) for group in groups for constraint in group.constraints or []}
    if not group_keys:
        return 0
    before = len(constraints)
    constraints[:] = [constraint for constraint in constraints if _constraint_loose_key(constraint) not in group_keys]
    return before - len(constraints)


def _constraint_loose_key(constraint: ConstraintIR) -> Tuple[str, str, str]:
    return (
        str(constraint.kind or ""),
        _normal_value(constraint.value),
        str(constraint.scope or ""),
    )


def _infer_nl_constraints(text: str) -> List[ConstraintIR]:
    text = _clean(text)
    if not text:
        return []
    inferred: List[ConstraintIR] = []
    inferred.extend(_infer_budget_constraints(text))
    inferred.extend(_infer_restaurant_cuisine_constraints(text))
    inferred.extend(_infer_restaurant_name_constraints(text))
    inferred.extend(_infer_hotel_name_constraints(text))
    inferred.extend(_infer_hotel_feature_constraints(text))
    inferred.extend(_infer_hotel_near_poi_constraints(text))
    inferred.extend(_infer_visit_time_window_constraints(text))
    inferred.extend(_infer_activity_duration_constraints(text))
    inferred.extend(_infer_visit_order_constraints(text))
    inferred.extend(_infer_attraction_name_constraints(text))
    inferred.extend(_infer_attraction_type_constraints(text))
    inferred.extend(_infer_innercity_mode_constraints(text))
    inferred.extend(_infer_intercity_mode_constraints(text))
    return inferred


def _infer_budget_constraints(text: str) -> List[ConstraintIR]:
    constraints: List[ConstraintIR] = []
    constraints.extend(_infer_free_attraction_budget_constraints(text))
    specs: Tuple[Tuple[str, str], ...] = (
        ("budget_total", r"(?:total|overall|whole\s+trip|trip|travel)(?:\s+travel)?"),
        ("budget_intercity", r"(?:cross[-\s]?city|inter[-\s]?city|between\s+cities|city[-\s]?to[-\s]?city)"),
        ("innercity_budget", r"(?:intra[-\s]?city|inner[-\s]?city|within\s+the\s+city|travel\s+within\s+the\s+city|transportation\s+within\s+the\s+city|city\s+transportation|getting\s+around\s+the\s+city|local\s+transport(?:ation)?)"),
        ("budget_hotel", r"(?:hotel|accommodation|lodging)"),
        ("budget_restaurant", r"(?:restaurant|restaurants|meal|meals|dining|food)"),
        ("budget_attraction", r"(?:sightseeing|attraction|attractions|ticket|tickets)"),
    )
    for kind, label in specs:
        constraints.extend(_budget_constraints_for_label(text, kind, label))
    return constraints


def _infer_free_attraction_budget_constraints(text: str) -> List[ConstraintIR]:
    constraints: List[ConstraintIR] = []
    patterns = (
        r"\bonly\s+(?:want\s+to\s+)?visit\s+free\s+attractions?\b",
        r"\bvisit\s+only\s+free\s+attractions?\b",
        r"\bonly\s+free\s+attractions?\b",
    )
    for pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            sentence = _sentence_for_match(text, match)
            constraints.append(
                ConstraintIR(
                    kind="budget_attraction",
                    operator="leq",
                    value=0.0,
                    unit="CNY",
                    text=sentence,
                    raw_text=sentence,
                    source="v2_parser_postprocess",
                    confidence=0.92,
                    metadata={"inferred_from": "free_attraction_phrase"},
                )
            )
    return constraints


def _budget_constraints_for_label(text: str, kind: str, label_pattern: str) -> List[ConstraintIR]:
    amount = r"([0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?)"
    patterns = (
        r"\b(?:the\s+)?(?:{})(?:\s+(?:transportation|transport|travel|trip|cost|expense|expenses))?\s+budget\s*(?:is|of|:|=)?\s*{}".format(label_pattern, amount),
        r"\b(?:the\s+)?budget\s+for\s+(?:{})(?:\s+(?:transportation|transport|travel|trip|cost|expense|expenses))?\s*(?:is|of|:|=)?\s*{}".format(label_pattern, amount),
        r"\b(?:a\s+)?budget\s+of\s+{}\s+for\s+(?:{})(?:\s+(?:transportation|transport|travel|trip|cost|expense|expenses))?".format(amount, label_pattern),
    )
    constraints: List[ConstraintIR] = []
    for pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            try:
                value = float(match.group(1).replace(",", ""))
            except (TypeError, ValueError):
                continue
            sentence = _sentence_for_match(text, match)
            constraints.append(
                ConstraintIR(
                    kind=kind,
                    operator="leq",
                    value=value,
                    unit="CNY",
                    text=sentence,
                    raw_text=sentence,
                    source="v2_parser_postprocess",
                    confidence=0.9,
                    metadata={"inferred_from": "budget_phrase"},
                )
            )
    return constraints


def _infer_restaurant_cuisine_constraints(text: str) -> List[ConstraintIR]:
    constraints: List[ConstraintIR] = []
    patterns: Tuple[Tuple[str, str], ...] = (
        (
            "forbid_any",
            r"(?:do\s+not\s+(?:want\s+to\s+|wish\s+to\s+)?(?:try|eat|have)|avoid)\s+restaurants?\s+of\s+(?:the\s+following\s+)?types?\s*[:：]?\s*([^.;\n]+)",
        ),
        (
            "forbid_any",
            r"(?:do\s+not\s+(?:want\s+to\s+|wish\s+to\s+)?(?:try|eat|have)|avoid)\s+restaurants?\s+of\s+the\s+type\s*[:：]?\s*([^.;\n]+)",
        ),
        (
            "forbid_any",
            r"(?:do\s+not\s+(?:want\s+to\s+|wish\s+to\s+)?(?:try|eat|have)|avoid)\s+(?:the\s+)?(?:following\s+)?restaurant\s+(?:types?|cuisines?)\s*[:：]?\s*([^.;\n]+)",
        ),
        (
            "forbid_any",
            r"(?:do\s+not\s+(?:want\s+to\s+|wish\s+to\s+)?(?:try|eat|have)|avoid)\s+(?:the\s+)?(?:following\s+)?types?\s+of\s+restaurants?\s*[:：]?\s*([^.;\n]+)",
        ),
        (
            "require_any",
            r"(?:want|wish|hope|prefer|would\s+like)\s+to\s+try\s+one\s+of\s+(?:the\s+)?(?:following\s+)?types?\s+of\s+restaurants?\s*[:：]?\s*([^.;\n]+)",
        ),
        (
            "require_any",
            r"(?:want|wish|hope|prefer|would\s+like)\s+to\s+try\s+one\s+of\s+(?:the\s+)?(?:following\s+)?restaurant\s+(?:types?|cuisines?)\s*[:：]?\s*([^.;\n]+)",
        ),
        (
            "require_any",
            r"(?:want|wish|hope|prefer|would\s+like)\s+to\s+try\s+one\s+of\s+(?:these\s+|the\s+following\s+|following\s+)?restaurant\s+(?:types?|cuisines?)\s*[:：]?\s*([^.;\n]+)",
        ),
        (
            "require_all",
            r"(?:want|wish|hope|prefer|would\s+like)\s+to\s+try\s+(?:the\s+)?(?:following\s+)?restaurant\s+(?:types?|cuisines?)\s*[:：]?\s*([^.;\n]+)",
        ),
        (
            "require_all",
            r"(?:want|wish|hope|prefer|would\s+like)?\s*(?:to\s+)?(?:try|eat|have|dine\s+at)\s+(?:an?\s+)?([A-Za-z][A-Za-z' -]{1,60}?(?:cuisine|food|buffet|seafood|snacks?|hot\s*pot|cafe))\s+restaurants?\b",
        ),
        (
            "require_all",
            r"(?:want|wish|hope|prefer|would\s+like)?\s*(?:to\s+)?(?:try|eat|have|dine\s+at)\s+(?:an?\s+)?restaurants?\s+of\s+(?:the\s+)?(?:type|cuisine)\s*[:：]?\s*([^.;\n]+)",
        ),
    )
    for operator, pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            sentence = _sentence_for_match(text, match)
            if operator.startswith("require") and _is_negative_context(sentence):
                continue
            raw_values = _strip_trailing_connectors(match.group(1))
            values = _split_cuisine_values(raw_values)
            values = [_clean_cuisine_value(value) for value in values]
            values = [value for value in values if value]
            if not values:
                continue
            constraints.append(
                ConstraintIR(
                    kind="restaurant_cuisine",
                    operator=operator,
                    value=values,
                    text=sentence,
                    raw_text=sentence,
                    source="v2_parser_postprocess",
                    confidence=0.88,
                    metadata={"inferred_from": "restaurant_cuisine_phrase"},
                )
            )
    return constraints


def _infer_restaurant_name_constraints(text: str) -> List[ConstraintIR]:
    constraints: List[ConstraintIR] = []
    patterns: Tuple[Tuple[str, str], ...] = (
        (
            "require_any",
            r"(?:want|wish|hope|prefer|would\s+like)\s+to\s+try\s+one\s+of\s+(?:these\s+|the\s+following\s+|following\s+)?restaurants?\s*[:：]\s*((?:(?:\bNo\.\s*)|[^.;\n])*)",
        ),
        (
            "require_all",
            r"(?:want|wish|hope|prefer|would\s+like)\s+to\s+try\s+(?:these\s+|the\s+following\s+|following\s+|the\s+)?restaurants?\s*[:：]\s*((?:(?:\bNo\.\s*)|[^.;\n])*)",
        ),
        (
            "require_all",
            r"(?:^|[\n;])\s*-?\s*(?:try|dine\s+at|visit)\s+(?:the\s+)?(?:following\s+)?restaurants?\s*[:：]\s*((?:(?:\bNo\.\s*)|[^.;\n])*)",
        ),
        (
            "require_all",
            r"(?:want|wish|hope|prefer|would\s+like)\s+to\s+dine\s+at\s+(?:these\s+|the\s+following\s+|following\s+|the\s+)?restaurants?\s*[:：]\s*((?:(?:\bNo\.\s*)|[^.;\n])*)",
        ),
        (
            "require_all",
            r"(?:want|wish|hope|prefer|would\s+like)\s+to\s+try\s+(?:the\s+)?restaurant\s+(?!types?\b|cuisines?\b)([^.;\n]+?)(?:[.;\n]|$)",
        ),
        (
            "require_all",
            r"(?:^|[\n;])\s*-?\s*(?:try|dine\s+at|visit)\s+(?:the\s+)?restaurant\s+(?!types?\b|cuisines?\b)([^.;\n]+?)(?:[.;\n]|$)",
        ),
        (
            "forbid_any",
            r"(?:do\s+not\s+(?:want\s+to\s+|wish\s+to\s+)?(?:dine\s+at|try)|avoid)\s+(?:the\s+)?(?:following\s+)?restaurants?\s*[:：]?\s*((?:(?:\bNo\.\s*)|[^.;\n])*)",
        ),
    )
    for operator, pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            if operator.startswith("require") and _is_negative_context(_sentence_for_match(text, match)):
                continue
            names = _split_entity_names(_strip_trailing_connectors(match.group(1)))
            if not names:
                continue
            constraints.append(
                ConstraintIR(
                    kind="restaurant_name",
                    operator=operator,
                    value=names,
                    text=_sentence_for_match(text, match),
                    raw_text=_sentence_for_match(text, match),
                    source="v2_parser_postprocess",
                    confidence=0.88,
                    metadata={"inferred_from": "restaurant_name_phrase"},
                )
            )
    return constraints


def _infer_attraction_name_constraints(text: str) -> List[ConstraintIR]:
    constraints: List[ConstraintIR] = []
    patterns: Tuple[Tuple[str, str], ...] = (
        (
            "require_all",
            r"(?:want|wish|hope|prefer|would\s+like)\s+to\s+visit\s+((?:(?:\bNo\.\s*)|[^.;\n])+?)(?:\s+between\s+[0-2]?\d:[0-5]\d\s+and\s+[0-2]?\d:[0-5]\d|[.;\n]|$)",
        ),
        (
            "forbid_any",
            r"(?:do\s+not\s+(?:want\s+to\s+|wish\s+to\s+)?visit|don't\s+(?:want\s+to\s+)?visit|dont\s+(?:want\s+to\s+)?visit|avoid)\s+([^.;\n]+?)(?:[.;\n]|$)",
        ),
    )
    for operator, pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            if operator.startswith("require") and _is_negative_context(_sentence_for_match(text, match)):
                continue
            raw = _strip_trailing_connectors(match.group(1))
            if _looks_like_visit_order_phrase(raw):
                continue
            if _looks_like_generic_attraction_types(raw):
                continue
            names = _split_entity_names(raw)
            names = [name for name in names if _looks_like_entity_name(name)]
            if not names:
                continue
            constraints.append(
                ConstraintIR(
                    kind="attraction_name",
                    operator=operator,
                    value=names,
                    text=_sentence_for_match(text, match),
                    raw_text=_sentence_for_match(text, match),
                    source="v2_parser_postprocess",
                    confidence=0.84,
                    metadata={"inferred_from": "attraction_name_phrase"},
                )
            )
    return constraints


def _infer_attraction_type_constraints(text: str) -> List[ConstraintIR]:
    constraints: List[ConstraintIR] = []
    patterns: Tuple[Tuple[str, str], ...] = (
        (
            "forbid_any",
            r"(?:do\s+not\s+(?:want\s+to\s+|wish\s+to\s+)?visit|don't\s+(?:want\s+to\s+)?visit|dont\s+(?:want\s+to\s+)?visit|avoid)\s+([^.;\n]+)",
        ),
        (
            "forbid_any",
            r"\bno\s+visits?\s+to\s+([^.;\n]+)",
        ),
        (
            "require_all",
            r"(?:want|wish|hope|prefer|would\s+like)\s+to\s+visit\s+([^.;\n]+)",
        ),
        (
            "require_all",
            r"\bvisit\s+([^.;\n]+)",
        ),
    )
    for operator, pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            sentence = _sentence_for_match(text, match)
            raw = _strip_following_negative_clause(_strip_trailing_connectors(match.group(1)))
            if operator.startswith("require") and _is_negative_context(raw):
                continue
            if _looks_like_named_attraction_entity(raw):
                continue
            values = _extract_known_attraction_types(raw)
            if not values:
                continue
            if values == ["park"] and _looks_like_capitalized_park_name(raw):
                continue
            constraints.append(
                ConstraintIR(
                    kind="attraction_type",
                    operator=operator,
                    value=values,
                    text=sentence,
                    raw_text=sentence,
                    source="v2_parser_postprocess",
                    confidence=0.86,
                    metadata={"inferred_from": "multi_attraction_type_phrase"},
                )
            )
    return constraints


def _infer_hotel_name_constraints(text: str) -> List[ConstraintIR]:
    constraints: List[ConstraintIR] = []
    patterns: Tuple[Tuple[str, str], ...] = (
        (
            "require_all",
            r"(?:want|wish|hope|prefer|would\s+like)\s+to\s+stay\s+at\s+(?:these\s+|the\s+following\s+|following\s+|the\s+)?hotels?\s*[:：]\s*((?:(?:\bNo\.\s*)|[^.;\n])*)",
        ),
        (
            "require_all",
            r"(?:^|[\n;])\s*-?\s*stay\s+at\s+(?:the\s+)?(?:following\s+)?hotels?\s*[:：]\s*((?:(?:\bNo\.\s*)|[^.;\n])*)",
        ),
        (
            "require_all",
            r"(?:^|[.;\n])\s*-?\s*stay\s+at\s+((?:(?:\bNo\.\s*)|[^.;\n])*)",
        ),
        (
            "require_all",
            r"(?:,\s*|\s+)and\s+stay\s+at\s+((?:(?:\bNo\.\s*)|[^.;\n])*)",
        ),
    )
    for operator, pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            sentence = _sentence_for_match(text, match)
            if _is_negative_context(sentence):
                continue
            raw = _strip_trailing_connectors(match.group(1))
            # A contained stay window is already represented by the Phase 2
            # hotel-name and visit-time-window constraints.  The looser
            # fallback phrase matcher must not absorb ``between HH:MM`` into
            # the hotel name and then displace that exact constraint.
            raw = re.sub(
                r"\s+between\s+[0-2]?\d:[0-5]\d\s+and\s+[0-2]?\d:[0-5]\d\s*$",
                "",
                raw,
                flags=re.IGNORECASE,
            ).strip()
            lowered = raw.casefold()
            if not raw or re.search(r"\bfor\s+(?:at\s+least|no\s+less\s+than|more\s+than|over)\s+\d+\s*(?:minutes?|mins?|hours?|hrs?)\b", lowered):
                continue
            if re.match(r"^(?:a|an|the)\s+hotels?\s+(?:with|that|of|type)\b", lowered):
                continue
            names = _split_entity_names(raw)
            names = [name for name in names if _looks_like_entity_name(name)]
            if not names:
                continue
            constraints.append(
                ConstraintIR(
                    kind="hotel_name",
                    operator=operator,
                    value=names,
                    text=sentence,
                    raw_text=sentence,
                    source="v2_parser_postprocess",
                    confidence=0.84,
                    metadata={"inferred_from": "hotel_name_phrase"},
                )
            )
    return constraints


def _infer_hotel_feature_constraints(text: str) -> List[ConstraintIR]:
    constraints: List[ConstraintIR] = []
    patterns: Tuple[Tuple[str, str], ...] = (
        (
            "forbid_any",
            r"(?:do\s+not\s+(?:want\s+to\s+|wish\s+to\s+)?stay\s+at|avoid)\s+hotels?\s+with\s+([^.;\n]+)",
        ),
        (
            "forbid_any",
            r"(?:do\s+not\s+(?:want\s+to\s+|wish\s+to\s+)?stay\s+(?:at|in)|avoid)\s+hotels?\s+(?:that\s+)?(?:offer|offers|provide|provides|have|has)\s+([^.;\n]+)",
        ),
        (
            "require_all",
            r"(?:want|wish|hope|prefer|would\s+like)\s+to\s+stay\s+(?:at|in)\s+(?:a\s+)?hotels?\s+with\s+([^.;\n]+)",
        ),
        (
            "require_all",
            r"(?:want|wish|hope|prefer|would\s+like)\s+to\s+stay\s+(?:at|in)\s+(?:a\s+)?hotels?\s+(?:that\s+)?(?:offer|offers|provide|provides|have|has)\s+([^.;\n]+)",
        ),
        (
            "require_any",
            r"(?:want|wish|hope|prefer|would\s+like)\s+to\s+stay\s+(?:at|in)\s+(?:one\s+of\s+)?(?:the\s+)?(?:following\s+)?hotels?\s+types?\s*[:：]\s*([^.;\n]+)",
        ),
        (
            "require_all",
            r"(?:want|wish|hope|prefer|would\s+like)\s+to\s+stay\s+(?:at|in)\s+(?:a\s+)?([^.;\n]+?)-type\s+hotels?",
        ),
        (
            "require_all",
            r"(?:want|wish|hope|prefer|would\s+like)\s+to\s+stay\s+(?:at|in)\s+(?:a\s+)?([^.;\n]+?)\s+type\s+hotels?",
        ),
        (
            "require_all",
            r"hotels?\s+with\s+([^.;\n]+)",
        ),
        (
            "require_all",
            r"(?:hotel|accommodation)\s+types?\s*[:：]\s*([^.;\n]+)",
        ),
        (
            "require_all",
            r"(?:hotel|accommodation)\s+type\s*[:：]\s*([^.;\n]+)",
        ),
        (
            "require_all",
            r"(?:hotel|accommodation)\s+of\s+the\s+type\s+([^.;\n]+)",
        ),
        (
            "require_all",
            r"(?:hotel|accommodation)\s+of\s+type\s+([^.;\n]+)",
        ),
        (
            "require_all",
            r"(?:hotel|accommodation)\s+of\s+(?:this\s+)?type\s*[:：]?\s*([^.;\n]+)",
        ),
    )
    for operator, pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            sentence = _sentence_for_match(text, match)
            if operator.startswith("require") and _is_negative_context(sentence):
                continue
            if operator == "require_all" and re.search(r"\bone\s+of\s+(?:the\s+)?(?:following\s+)?hotels?\s+types?\b", sentence, flags=re.IGNORECASE):
                continue
            raw = _strip_trailing_connectors(match.group(1))
            values = [_canonical_hotel_feature(value) for value in _split_entity_names(raw)]
            values = [value for value in values if value]
            if not values:
                continue
            constraints.append(
                ConstraintIR(
                    kind="hotel_feature",
                    operator=operator,
                    value=values,
                    text=sentence,
                    raw_text=sentence,
                    source="v2_parser_postprocess",
                    confidence=0.87,
                    metadata={"inferred_from": "hotel_feature_phrase"},
                )
            )
    return constraints


def _infer_hotel_near_poi_constraints(text: str) -> List[ConstraintIR]:
    constraints: List[ConstraintIR] = []
    pattern = r"(?:want|wish|hope|prefer|would\s+like)?\s*(?:accommodation|hotel|stay|staying)[^.;\n]*?\bwithin\s+([0-9]+(?:\.[0-9]+)?)\s*km\s+of\s+([^.;\n]+)"
    for match in re.finditer(pattern, text, flags=re.IGNORECASE):
        poi = re.sub(r"^(?:the|a|an)\s+", "", _clean_name(match.group(2)), flags=re.IGNORECASE)
        if not poi:
            continue
        constraints.append(
            ConstraintIR(
                kind="hotel_near_poi",
                operator="require_any",
                value={"poi": poi, "distance": float(match.group(1)), "unit": "km"},
                text=_sentence_for_match(text, match),
                raw_text=_sentence_for_match(text, match),
                source="v2_parser_postprocess",
                confidence=0.86,
                metadata={"inferred_from": "hotel_near_poi_phrase"},
            )
        )
    return constraints


def _infer_visit_time_window_constraints(text: str) -> List[ConstraintIR]:
    constraints: List[ConstraintIR] = []
    patterns: Tuple[Tuple[str, str, str], ...] = (
        (
            "leave",
            "no_earlier_than",
            r"(?:want|wish|hope|prefer|would\s+like)?\s*(?:to\s+)?(?:leave|depart\s+from|departure\s+from)\s+([^.;\n]+?)\s+no\s+earlier\s+than\s+([0-2]?\d:[0-5]\d)",
        ),
        (
            "leave",
            "no_later_than",
            r"(?:want|wish|hope|prefer|would\s+like)?\s*(?:to\s+)?(?:leave|depart\s+from|departure\s+from)\s+([^.;\n]+?)\s+no\s+later\s+than\s+([0-2]?\d:[0-5]\d)",
        ),
        (
            "arrive",
            "no_later_than",
            r"(?:want|wish|hope|prefer|would\s+like)?\s*(?:to\s+)?(?:arrive\s+at|reach|get\s+to|arrival\s+at)\s+([^.;\n]+?)\s+no\s+later\s+than\s+([0-2]?\d:[0-5]\d)",
        ),
        (
            "arrive",
            "no_earlier_than",
            r"(?:want|wish|hope|prefer|would\s+like)?\s*(?:to\s+)?(?:arrive\s+at|reach|get\s+to|arrival\s+at)\s+([^.;\n]+?)\s+no\s+earlier\s+than\s+([0-2]?\d:[0-5]\d)",
        ),
    )
    for side, relation, pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            sentence = _sentence_for_match(text, match)
            if _is_negative_context(sentence):
                continue
            poi = _clean_name(_strip_trailing_connectors(match.group(1)))
            if not poi:
                continue
            constraints.append(
                ConstraintIR(
                    kind="visit_time_window",
                    operator="require_all",
                    value={"poi": poi, side: {"relation": relation, "time": match.group(2)}},
                    text=sentence,
                    raw_text=sentence,
                    source="v2_parser_postprocess",
                    confidence=0.87,
                    metadata={"inferred_from": "visit_time_window_phrase"},
                )
            )
    return constraints


def _infer_innercity_mode_constraints(text: str) -> List[ConstraintIR]:
    constraints: List[ConstraintIR] = []
    for clause in _transport_constraint_clauses(text):
        lowered = clause.casefold()
        if not re.search(r"\b(?:do\s+not|don't|dont|avoid|prefer\s+not|no\s+|not\s+wish|not\s+want)\b", lowered):
            continue
        if not re.search(r"\b(?:within\s+the\s+city|intra[-\s]?city|inner[-\s]?city|city\s+transportation|getting\s+around|travel\s+within\s+the\s+city|transportation\s+within\s+the\s+city)\b", lowered):
            continue
        modes = _extract_innercity_modes(clause)
        if not modes:
            continue
        constraints.append(
            ConstraintIR(
                kind="innercity_mode",
                operator="forbid_any",
                value=modes,
                text=clause,
                raw_text=clause,
                source="v2_parser_postprocess",
                confidence=0.89,
                metadata={"inferred_from": "negative_innercity_mode_phrase"},
            )
        )
    return constraints


def _transport_constraint_clauses(text: str) -> List[str]:
    clauses: List[str] = []
    for chunk in re.split(r"(?:[.;\n]+|\s+\d+\.\s+)", str(text or "")):
        cleaned = _clean(chunk)
        if cleaned:
            clauses.append(cleaned)
    return clauses


def _extract_innercity_modes(text: str) -> List[str]:
    lowered = str(text or "").casefold()
    modes: List[str] = []
    if re.search(r"\b(?:taxi|taxis|cab|cabs)\b", lowered):
        modes.append("taxi")
    if re.search(r"\b(?:metro|subway)\b", lowered):
        modes.append("metro")
    if re.search(r"\b(?:bus|buses)\b", lowered):
        modes.append("bus")
    if re.search(r"\b(?:walk|walking|on\s+foot)\b", lowered):
        modes.append("walk")
    return modes


def _infer_intercity_mode_constraints(text: str) -> List[ConstraintIR]:
    constraints: List[ConstraintIR] = []
    patterns: Tuple[Tuple[str, str, str, str], ...] = (
        ("forbid_any", "outbound", "airplane", r"(?:do\s+not|don't|dont|avoid|not\s+want\s+to)\s+(?:want\s+to\s+)?(?:fly|take\s+(?:an?\s+)?(?:airplane|flight|plane))\s+(?:to|towards?)\s+(?:the\s+)?(?:destination|target|city)"),
        ("forbid_any", "outbound", "train", r"(?:do\s+not|don't|dont|avoid|not\s+want\s+to)\s+(?:want\s+to\s+)?take\s+(?:a\s+)?train\s+(?:to|towards?)\s+(?:the\s+)?(?:destination|target|city)"),
        ("forbid_any", "return", "airplane", r"(?:do\s+not|don't|dont|avoid|not\s+want\s+to)\s+(?:want\s+to\s+)?(?:fly|take\s+(?:an?\s+)?(?:airplane|flight|plane))\s+(?:back|for\s+the\s+return|to\s+return|on\s+return)"),
        ("forbid_any", "return", "train", r"(?:do\s+not|don't|dont|avoid|not\s+want\s+to)\s+(?:want\s+to\s+)?take\s+(?:a\s+)?train\s+(?:back|for\s+the\s+return|to\s+return|on\s+return)"),
        ("require_any", "outbound", "airplane", r"(?:want|wish|hope|prefer|would\s+like)\s+to\s+(?:fly|take\s+(?:an?\s+)?(?:airplane|flight|plane))\s+(?:to|towards?)\s+(?:the\s+)?(?:destination|target|city)"),
        ("require_any", "outbound", "train", r"(?:want|wish|hope|prefer|would\s+like)\s+to\s+take\s+(?:a\s+)?train\s+(?:to|towards?)\s+(?:the\s+)?(?:destination|target|city)"),
        ("require_any", "outbound", "airplane", r"(?:want|wish|hope|prefer|would\s+like)\s+to\s+travel\s+(?:to|towards?)\s+(?:the\s+)?(?:destination|target|city)\s+by\s+(?:airplane|flight|plane)"),
        ("require_any", "outbound", "train", r"(?:want|wish|hope|prefer|would\s+like)\s+to\s+travel\s+(?:to|towards?)\s+(?:the\s+)?(?:destination|target|city)\s+by\s+train"),
        ("require_any", "return", "airplane", r"(?:want|wish|hope|prefer|would\s+like)\s+to\s+(?:fly|take\s+(?:an?\s+)?(?:airplane|flight|plane))\s+(?:back|for\s+the\s+return|to\s+return|on\s+return)"),
        ("require_any", "return", "train", r"(?:want|wish|hope|prefer|would\s+like)\s+to\s+take\s+(?:a\s+)?train\s+(?:back|for\s+the\s+return|to\s+return|on\s+return)"),
        ("require_any", "return", "airplane", r"(?:want|wish|hope|prefer|would\s+like).*?\breturn\s+by\s+(?:airplane|flight|plane)"),
        ("require_any", "return", "train", r"(?:want|wish|hope|prefer|would\s+like).*?\breturn\s+by\s+train"),
    )
    for operator, scope, mode, pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            constraints.append(
                ConstraintIR(
                    kind="intercity_mode",
                    operator=operator,
                    value={scope: mode},
                    scope=scope,
                    text=_sentence_for_match(text, match),
                    raw_text=_sentence_for_match(text, match),
                    source="v2_parser_postprocess",
                    confidence=0.88,
                    metadata={"inferred_from": "directional_intercity_phrase"},
                )
            )
    return constraints


def _infer_activity_duration_constraints(text: str) -> List[ConstraintIR]:
    constraints: List[ConstraintIR] = []
    patterns: Tuple[Tuple[int, int, str], ...] = (
        (
            3,
            1,
            r"(?:spend|stay|remain)\s+(?:at\s+least|no\s+less\s+than|more\s+than|over)\s+([0-9]+)\s*(minutes?|mins?|hours?|hrs?)\s+(?:at|in)\s+([^.;\n]+)",
        ),
        (
            1,
            2,
            r"(?:spend|stay|remain|visit|tour)\s+(?:at|in)\s+([^.;\n]+?)\s+(?:for\s+)?(?:at\s+least|no\s+less\s+than|more\s+than|over)\s+([0-9]+)\s*(minutes?|mins?|hours?|hrs?)",
        ),
    )
    for name_group, number_group, pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            sentence = _sentence_for_match(text, match)
            if _is_negative_context(sentence):
                continue
            poi = _clean_name(_strip_trailing_connectors(match.group(name_group)))
            if not poi:
                continue
            minutes = _duration_minutes(match.group(number_group), match.group(number_group + 1))
            if minutes <= 0:
                continue
            constraints.append(
                ConstraintIR(
                    kind="visit_duration",
                    operator="geq",
                    value={"poi": poi, "minutes": minutes},
                    unit="minute",
                    text=sentence,
                    raw_text=sentence,
                    source="v2_parser_postprocess",
                    confidence=0.84,
                    metadata={"inferred_from": "activity_duration_phrase"},
                )
            )
    return constraints


def _infer_visit_order_constraints(text: str) -> List[ConstraintIR]:
    constraints: List[ConstraintIR] = []
    patterns: Tuple[str, ...] = (
        r"\bfirst\s+(?:go\s+to|visit|try|eat\s+at|dine\s+at)\s+(.+?)\s*,?\s+then\s+(?:(?:go\s+to|visit|try|eat\s+at|dine\s+at)\s+)?([^.;\n]+)",
        r"\b(?:go\s+to|visit|try|eat\s+at|dine\s+at)\s+(.+?)\s+before\s+(?:going\s+to|visiting|trying|eating\s+at|dining\s+at)\s+([^.;\n]+)",
    )
    for pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            sentence = _sentence_for_match(text, match)
            if _is_negative_context(sentence):
                continue
            before = _clean_name(_strip_trailing_connectors(match.group(1))).strip(" .,:;")
            after = _clean_name(_strip_trailing_connectors(match.group(2))).strip(" .,:;")
            if not before or not after:
                continue
            constraints.append(
                ConstraintIR(
                    kind="visit_order",
                    operator="before",
                    value={"before": before, "after": after},
                    text=sentence,
                    raw_text=sentence,
                    source="v2_parser_postprocess",
                    confidence=0.9,
                    metadata={"inferred_from": "visit_order_phrase"},
                )
            )
    return constraints


def _duration_minutes(amount: Any, unit: Any) -> int:
    try:
        value = float(str(amount).strip())
    except (TypeError, ValueError):
        return 0
    unit_text = str(unit or "").casefold()
    if unit_text.startswith(("hour", "hr")):
        value *= 60.0
    return int(round(value))


def _negative_convertible_kind(kind: str) -> bool:
    return kind in {
        "hotel_name",
        "restaurant_name",
        "attraction_name",
        "hotel_feature",
        "restaurant_cuisine",
        "attraction_type",
        "innercity_mode",
        "intercity_mode",
    }


def _is_negative_context(text: str) -> bool:
    lowered = str(text or "").casefold()
    return bool(re.search(r"\b(?:do\s+not|don't|dont|avoid|not\s+want|no\s+need|forbid|without)\b", lowered))


def _is_negative_constraint_context(text: str, constraint: ConstraintIR) -> bool:
    lowered = str(text or "").casefold()
    negative = re.search(r"\b(?:do\s+not|don't|dont|avoid|not\s+want|no\s+need|forbid|without)\b", lowered)
    if not negative:
        return False
    value_positions = []
    for value in _as_list(constraint.value):
        token = str(value or "").casefold().strip()
        if not token:
            continue
        position = lowered.find(token)
        if position >= 0:
            value_positions.append(position)
    if value_positions and negative.start() > min(value_positions):
        return False
    return True


def _has_equivalent_forbid(items: List[ConstraintIR], replacement: ConstraintIR) -> bool:
    key = _constraint_key(replacement)
    for item in items:
        if item is replacement:
            continue
        if str(item.operator or "") != "forbid_any":
            continue
        if _constraint_key(item) == key:
            return True
    return False


def _is_spurious_restaurant_cuisine(constraint: ConstraintIR) -> bool:
    if constraint.kind != "restaurant_cuisine":
        return False
    text = (constraint.text or constraint.raw_text or "").casefold()
    values = [str(value).strip().casefold() for value in _as_list(constraint.value)]
    if (
        re.search(r"\brestaurants?\s*[:：]", text)
        and not re.search(r"\brestaurant\s+(?:types?|cuisines?)\s*[:：]", text)
        and not re.search(r"\btypes?\s+of\s+restaurants?\s*[:：]", text)
    ):
        return True
    if values in (["the"], ["following"], ["the following restaurants"], ["one of these"], ["one of the following"], ["cuisine"], ["types"]):
        return True
    return any(value.startswith("the following restaurants") or value in {"one of these", "one of the following", "cuisine", "types"} for value in values)


def _is_spurious_restaurant_name_type_constraint(constraint: ConstraintIR) -> bool:
    if constraint.kind != "restaurant_name":
        return False
    text = (constraint.text or constraint.raw_text or "").casefold()
    values = [str(value).strip().casefold() for value in _as_list(constraint.value)]
    if re.search(r"\brestaurants?\s+of\s+(?:the\s+following\s+)?types?\b", text):
        return True
    if re.search(r"\brestaurants?\s+serving\s+[^.;\n]*\bcuisine\b", text):
        return True
    return any(
        value.startswith("of the following type")
        or value.startswith("of the types ")
        or value.startswith("of the type")
        or value.startswith("of the type ")
        or value.startswith("of type ")
        or value.startswith("serving ") and "cuisine" in value
        or value in {"seafood", "other", "korean cuisine", "bakery", "desserts", "bakery and desserts"}
        for value in values
    )


def _is_spurious_attraction_name_type_constraint(constraint: ConstraintIR) -> bool:
    if constraint.kind != "attraction_name":
        return False
    values = [str(value).strip() for value in _as_list(constraint.value)]
    if not values:
        return False
    return all(_looks_like_attraction_type_value(value) for value in values)


def _is_spurious_hotel_name_feature_constraint(constraint: ConstraintIR) -> bool:
    if constraint.kind != "hotel_name":
        return False
    text = (constraint.text or constraint.raw_text or "").casefold()
    values = [str(value).strip().casefold() for value in _as_list(constraint.value)]
    if re.search(r"\bhotel\s+of\s+(?:this\s+)?types?\b|\bhotel\s+types?\b|\bhotel\s+with\b|\bhotel\s+that\s+(?:has|have|offers?|provides?)\b", text):
        return True
    return any(
        ("hotel of" in value and "type" in value)
        or value.startswith("a hotel with ")
        or value.startswith("hotel with ")
        for value in values
    )


def _is_spurious_family_room_hotel_type(constraint: ConstraintIR) -> bool:
    if constraint.kind != "room_type":
        return False
    values = [str(value).strip().casefold() for value in _as_list(constraint.value)]
    if "family" not in values and "family room" not in values:
        return False
    text = (constraint.text or constraint.raw_text or "").casefold()
    return bool(
        re.search(r"\b(?:hotel|accommodation)\s+types?\b", text)
        or re.search(r"\bfamily\s+room\s+(?:type\s+)?hotels?\b", text)
        or re.search(r"\btype\s+hotels?\b", text)
    )


def _is_spurious_intercity_forbid_from_positive_return(constraint: ConstraintIR) -> bool:
    if constraint.kind != "intercity_mode" or str(constraint.operator or "") != "forbid_any":
        return False
    if not isinstance(constraint.value, Mapping):
        return False
    mode = str(constraint.value.get("return") or "").casefold().strip()
    if mode not in {"airplane", "train"}:
        return False
    text = (constraint.text or constraint.raw_text or "")
    pattern = r"\breturn\s+by\s+{}\b".format("airplane|flight|plane" if mode == "airplane" else "train")
    match = re.search(pattern, text, flags=re.IGNORECASE)
    if not match:
        return False
    prefix = text[max(0, match.start() - 48) : match.start()]
    return not re.search(r"\b(?:do\s+not|don't|dont|avoid|not\s+want)\b", prefix, flags=re.IGNORECASE)


def _is_spurious_capitalized_park_type(constraint: ConstraintIR) -> bool:
    if constraint.kind != "attraction_type":
        return False
    values = [str(value).strip().casefold() for value in _as_list(constraint.value)]
    if values != ["park"]:
        return False
    text = constraint.text or constraint.raw_text or ""
    return _looks_like_capitalized_park_name(text)


def _looks_like_capitalized_park_name(text: str) -> bool:
    return bool(re.search(r"\b[A-Z][A-Za-z0-9'&-]*(?:\s+[A-Z][A-Za-z0-9'&-]*)*\s+Park\b", text))


def _looks_like_named_attraction_entity(text: str) -> bool:
    value = str(text or "").strip()
    if re.search(r"\b[A-Z][A-Za-z0-9'&-]*(?:\s+[A-Z][A-Za-z0-9'&-]*)*\s+Museum\s+of\b", value):
        return True
    museum_match = re.search(r"\b([A-Z][A-Za-z0-9'&-]*(?:\s+[A-Z][A-Za-z0-9'&-]*)*)\s+Museum\b", value)
    if museum_match and museum_match.group(1).strip().casefold() not in {"art"}:
        return True
    if re.search(r"\b[A-Z][A-Za-z0-9'&-]*(?:\s+[A-Z][A-Za-z0-9'&-]*)*\s+(?:Park|Garden|Temple|Museum)\s*(?:\(|$)", value):
        return True
    return False


def _looks_like_generic_attraction_types(raw: str) -> bool:
    lowered = str(raw or "").casefold()
    if re.search(r"\b(?:a|an|any)\s+(?:park|museum|university|historical|natural|commercial|cultural|amusement|scenic|campus|site|garden)\b", lowered):
        return True
    return len(_extract_known_attraction_types(raw)) >= 2


def _looks_like_visit_order_phrase(raw: str) -> bool:
    lowered = str(raw or "").casefold()
    return bool(re.search(r"\bfirst\b.*\bthen\b|\bfirst\s+(?:go\s+to|visit|try)\b|\bthen\s+(?:go\s+to|visit|try)\b", lowered))


def _looks_like_entity_name(value: str) -> bool:
    text = str(value or "").strip()
    if not text:
        return False
    lowered = text.casefold()
    if lowered in _GENERIC_ATTRACTION_TYPES:
        return False
    if _looks_like_attraction_type_value(text):
        return False
    if re.match(r"^(?:a|an|any|the)\s+(?:park|museum|university|historical|natural|commercial|cultural|amusement|scenic|campus|site|garden)\b", lowered):
        return False
    return bool(re.search(r"[A-Z]", text) or "(" in text or "'" in text)


def _looks_like_attraction_type_value(value: str) -> bool:
    text = re.sub(r"^(?:a|an|any|the)\s+", "", str(value or "").strip(), flags=re.IGNORECASE)
    text = text.strip(" .,:;")
    if not text:
        return False
    lowered = text.casefold()
    if lowered in _GENERIC_ATTRACTION_TYPES:
        return True
    extracted = _extract_known_attraction_types(text)
    return len(extracted) == 1 and _norm_type_text(text) in {_norm_type_text(item) for item in extracted}


def _extract_known_attraction_types(raw: str) -> List[str]:
    lowered = str(raw or "").casefold()
    values: List[str] = []
    for label, patterns in _ATTRACTION_TYPE_PATTERNS:
        if any(re.search(pattern, lowered) for pattern in patterns):
            values.append(label)
    if "Amusement Park/Sports Entertainment" in values:
        values = [value for value in values if value not in {"amusement park", "sports entertainment", "park"}]
    if any(value in values for value in {"Art Museum", "Museum/Memorial Hall"}):
        values = [value for value in values if value != "museum"]
    return values


_GENERIC_ATTRACTION_TYPES = {
    "art museum",
    "cultural landscape",
    "cultural landscapes",
    "cultural tourism area",
    "cultural tourism areas",
    "garden",
    "gardens",
    "museum/memorial hall",
    "museum memorial hall",
    "other",
    "park",
    "parks",
    "red tourism sites",
    "red tourism site",
    "university campus",
    "historical site",
    "historical sites",
    "natural scenery",
    "natural sceneries",
    "commercial district",
    "commercial districts",
    "amusement park",
    "amusement parks",
    "sports entertainment",
    "museum",
}


_ATTRACTION_TYPE_PATTERNS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("Amusement Park/Sports Entertainment", (r"\bamusement\s+parks?\s*/\s*sports?\s+entertainment\b",)),
    ("Museum/Memorial Hall", (r"\bmuseum\s*/\s*memorial\s+hall\b", r"\bmuseum\s+memorial\s+hall\b", r"\bmemorial\s+halls?\b")),
    ("Art Museum", (r"\bart\s+museums?\b",)),
    ("Red tourism sites", (r"\bred\s+tourism\s+sites?\b",)),
    ("Cultural Landscape", (r"\bcultural\s+landscapes?\b",)),
    ("Cultural Tourism Area", (r"\bcultural\s+tourism\s+areas?\b",)),
    ("university campus", (r"\buniversity\s+campus\b", r"\bcampus\b")),
    ("historical site", (r"\bhistorical\s+sites?\b", r"\bhistoric\s+sites?\b")),
    ("natural scenery", (r"\bnatural\s+scener(?:y|ies)\b",)),
    ("Garden", (r"\bgardens?\b",)),
    ("Other", (r"\bother\b",)),
    ("commercial district", (r"\bcommercial\s+districts?\b",)),
    ("amusement park", (r"\bamusement\s+parks?\b",)),
    ("sports entertainment", (r"\bsports?\s+entertainment\b",)),
    ("museum", (r"\bmuseums?\b",)),
    ("park", (r"\bparks?\b",)),
)


def _norm_type_text(value: Any) -> str:
    text = re.sub(r"^(?:a|an|any|the)\s+", "", str(value or "").casefold().strip())
    return "".join(ch for ch in text if ch.isalnum())


def _canonical_hotel_feature(value: str) -> str:
    text = re.sub(r"^(?:a|an|any|the)\s+", "", _clean_name(_strip_trailing_connectors(value)), flags=re.IGNORECASE)
    key = re.sub(r"\s+", " ", text).casefold().strip()
    aliases = {
        "free parking": "Free parking",
        "parking lot": "Parking lot",
        "swimming pool": "Swimming pool",
        "pool": "Swimming pool",
        "family room": "Family Room",
        "family rooms": "Family Room",
        "multifunction hall": "Multifunction Hall",
        "spa": "SPA",
        "sauna": "Sauna",
        "single bed room": "Single bed room",
        "homestay": "homestay",
    }
    return aliases.get(key, text)


def _canonical_time_window_target(value: Any) -> str:
    text = _clean_name(value)
    text = re.sub(
        r"^.*\b(?:want|wish|hope|prefer|would\s+like)\s+to\s+(?:visit|try|arrive\s+at|leave)\s+",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"^(?:the|a|an)\s+", "", text, flags=re.IGNORECASE)
    return _clean_name(text)


def _extend_unique(target: List[ConstraintIR], additions: List[ConstraintIR]) -> int:
    added = 0
    by_key = {_constraint_key(item): item for item in target}
    for item in additions:
        key = _constraint_key(item)
        existing = by_key.get(key)
        if existing is not None:
            _merge_duplicate_constraint_metadata(existing, item)
            continue
        target.append(item)
        by_key[key] = item
        added += 1
    return added


def _merge_duplicate_constraint_metadata(existing: ConstraintIR, incoming: ConstraintIR) -> None:
    incoming_source = str(incoming.source or "")
    incoming_metadata = dict(incoming.metadata or {})
    if incoming_source != "hard_logic_py" and not incoming_metadata.get("exact_hard_logic"):
        return
    existing.metadata = {
        **dict(existing.metadata or {}),
        **incoming_metadata,
        "exact_hard_logic": True,
        "hard_logic_source": incoming.raw_text or incoming.text or "",
    }
    if not existing.raw_text and incoming.raw_text:
        existing.raw_text = incoming.raw_text
    if not existing.text and incoming.text:
        existing.text = incoming.text


def _dedupe_constraint_list(items: List[ConstraintIR]) -> None:
    seen = set()
    result: List[ConstraintIR] = []
    for item in items:
        key = _constraint_key(item)
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    items[:] = result


def _constraint_key(constraint: ConstraintIR) -> Tuple[str, str, str, str]:
    return (
        str(constraint.kind or ""),
        str(constraint.operator or ""),
        _normal_value(constraint.value),
        str(constraint.scope or ""),
    )


def _normal_value(value: Any) -> str:
    if isinstance(value, Mapping):
        return repr(sorted((str(key), _normal_value(item)) for key, item in value.items()))
    if isinstance(value, (list, tuple, set)):
        return repr(sorted(_normal_value(item) for item in value))
    return str(value or "").casefold().strip()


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


def _split_entity_names(raw: str) -> List[str]:
    text = re.sub(
        r"^(?:one\s+of\s+)?(?:the\s+)?(?:(?:these|following)\s+)?(?:hotels?|restaurants?|attractions?)\s*[:：]\s*",
        "",
        str(raw or "").strip(" ."),
        flags=re.IGNORECASE,
    )
    parts: List[str] = []
    buf: List[str] = []
    depth = 0
    i = 0
    while i < len(text):
        char = text[i]
        if char == "(":
            depth += 1
        elif char == ")" and depth:
            depth -= 1
        if depth == 0 and char == ",":
            parts.append("".join(buf))
            buf = []
            i += 1
            continue
        if depth == 0 and text[i : i + 5].casefold() == " and " and not _and_belongs_to_entity_name(text, i):
            parts.append("".join(buf))
            buf = []
            i += 5
            continue
        if depth == 0 and text[i : i + 4].casefold() == " or ":
            parts.append("".join(buf))
            buf = []
            i += 4
            continue
        buf.append(char)
        i += 1
    if buf:
        parts.append("".join(buf))
    cleaned = [_clean_name(part) for part in parts if _clean_name(part)]
    cleaned = [part for part in cleaned if not _looks_like_spurious_entity_tail(part)]
    return _merge_and_entity_fragments(_merge_comma_entity_fragments(cleaned))


def _and_belongs_to_entity_name(text: str, index: int) -> bool:
    left = re.sub(r"^(?:and|or)\s+", "", text[:index].rsplit(",", 1)[-1].strip(), flags=re.IGNORECASE)
    right_tail = text[index + 5 :]
    next_and = re.search(r"\s+and\s+", right_tail, flags=re.IGNORECASE)
    next_comma = right_tail.find(",")
    cutoffs = [len(right_tail)]
    if next_and:
        cutoffs.append(next_and.start())
    if next_comma >= 0:
        cutoffs.append(next_comma)
    right = right_tail[: min(cutoffs)].strip()
    if not left or not right:
        return False
    if re.search(r"\bmuseum\s+of\s+\w+$", left, flags=re.IGNORECASE) and len(re.findall(r"[A-Za-z0-9]+", right)) <= 3:
        return True
    # Preserve compound proper names such as ``China Science and Technology
    # Museum``.  A preceding entity suffix still wins below, so a real list
    # such as ``Olympic Park and Palace Museum`` remains split.
    if (
        re.search(r"\b(?:museum|library|park|garden|temple|palace|tower|center|centre)$", right, flags=re.IGNORECASE)
        and re.match(r"^[A-Z]", left)
        and not re.search(r"\b(?:restaurant|branch|hotel|inn|mansion|pavilion|house|museum|library|park|garden|temple|palace|tower|center|centre)$", left, flags=re.IGNORECASE)
    ):
        return True
    if re.search(r"\b(?:restaurant|branch|hotel|inn|mansion|pavilion|house|museum|park|temple)\b", left, flags=re.IGNORECASE):
        return False
    return ":" in right and bool(re.match(r"^[A-Z][A-Za-z' -]+", left))


def _split_cuisine_values(raw: str) -> List[str]:
    text = str(raw or "").strip(" .,:;")
    special = {
        "bakery and desserts",
        "fast food and casual dining",
    }
    parts: List[str] = []
    for chunk in re.split(r",|\s+or\s+", text, flags=re.IGNORECASE):
        cleaned = _clean_name(chunk)
        if not cleaned:
            continue
        if cleaned.casefold() in special:
            parts.append(cleaned)
            continue
        if re.search(r"\s+and\s+", cleaned, flags=re.IGNORECASE):
            parts.extend(_clean_name(part) for part in re.split(r"\s+and\s+", cleaned, flags=re.IGNORECASE) if _clean_name(part))
        else:
            parts.append(cleaned)
    return [part for part in parts if part]


def _merge_comma_entity_fragments(parts: List[str]) -> List[str]:
    merged: List[str] = []
    for part in parts:
        if merged and _should_merge_entity_fragment(merged[-1], part):
            merged[-1] = _clean_name("{}, {}".format(merged[-1], part))
            continue
        merged.append(part)
    return merged


def _merge_and_entity_fragments(parts: List[str]) -> List[str]:
    merged: List[str] = []
    for part in parts:
        if merged and _should_merge_and_entity_fragment(merged[-1], part):
            merged[-1] = _clean_name("{} and {}".format(merged[-1], part))
            continue
        merged.append(part)
    return merged


def _should_merge_and_entity_fragment(previous: str, current: str) -> bool:
    prev = str(previous or "").strip()
    cur = str(current or "").strip()
    if not prev or not cur or ":" not in cur:
        return False
    if re.search(r"\b(?:restaurant|branch|hotel|inn|mansion|pavilion|house|museum|park|temple)\b", prev, flags=re.IGNORECASE):
        return False
    return bool(re.match(r"^[A-Z][A-Za-z' -]+", prev))


def _should_merge_entity_fragment(previous: str, current: str) -> bool:
    prev = str(previous or "").strip()
    cur = str(current or "").strip()
    if not prev or not cur:
        return False
    lowered_prev = prev.casefold()
    lowered_cur = cur.casefold()
    if (
        "·" in cur
        and re.search(r"\b(?:hotel|langham|westin|atour|restaurant|mansion|pavilion|house)\b", lowered_prev)
        and not re.search(r"\b(?:hotel|restaurant|house|noodle|cuisine|mansion|pavilion)\b", lowered_cur)
    ):
        return True
    if re.search(r"\b(?:shangri-la|langham|westin|atour)\b", lowered_prev) and lowered_cur in {
        "shanghai",
        "hangzhou",
        "nanjing",
        "suzhou",
        "chengdu",
        "chongqing",
        "shenzhen",
        "wuhan",
        "beijing",
    }:
        return True
    if re.search(r"\b(?:westin|langham|shangri-la)\b", lowered_prev) and re.search(r"\brestaurant\b", lowered_cur):
        return True
    if (
        re.search(r"\b(?:hotel|inn|hostel|resort)\b", lowered_prev)
        and re.search(
            r"\b(?:metro\s+station|station|road|street|avenue|district|airport|railway|l(a|u)jiazui)\b",
            lowered_cur,
        )
        and not re.search(
            r"\b(?:hotel|restaurant|inn|hostel|resort|branch|museum|park|garden|temple|palace|tower|center|centre)\b",
            lowered_cur,
        )
    ):
        return True
    if (
        re.search(r"\b(?:hotel|inn|hostel|resort)\b", lowered_prev)
        and re.search(r"\b(?:metro\s+station|station|road|street|avenue|district)\b", lowered_prev)
        and len(re.findall(r"[A-Za-z0-9]+", cur)) <= 3
        and not re.search(r"\b(?:hotel|restaurant|park|museum|tower|temple|garden|center|centre)\b", lowered_cur)
    ):
        return True
    return False


def _looks_like_spurious_entity_tail(value: str) -> bool:
    text = str(value or "").strip()
    text = re.sub(r"^\s*[-•]\s*", "", text)
    if re.match(r"^[0-2]?\d:[0-5]\d(?:\s|$)", text):
        return True
    if re.match(r"^(?:we are|we're|i am|i'm|our group|a group|one person|two of us)\b.*\b(?:travel(?:ing|ling)?|depart(?:ing)?|trip)\b", text, flags=re.IGNORECASE):
        return True
    return bool(
        re.match(
            r"^(?:(?:we|i)\s+)?(?:do\s+not|don't|dont|hope|want|wish|prefer|would\s+like|visit|arrive|leave|stay|serving)\b",
            text,
            flags=re.IGNORECASE,
        )
    )


def _strip_entity_list_prefix(value: str) -> str:
    return re.sub(
        r"^.*?(?:(?:these|following)\s+)?(?:hotels?|restaurants?|attractions?)\s*[:：]\s*",
        "",
        str(value or "").strip(),
        count=1,
        flags=re.IGNORECASE,
    )


def _clean_name(value: str) -> str:
    text = re.sub(r"\s+", " ", str(value or "").strip(" .,:;"))
    text = re.split(r"\s+-\s+(?:we|i|do|don't|dont|requirements?)\b", text, maxsplit=1, flags=re.IGNORECASE)[0].strip()
    text = re.sub(r"^(?:first|then|next|afterwards)\s+(?:(?:go\s+)?to|visit|try|arrive\s+at)\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^(?:first|then|next|afterwards)\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+\bfirst\b$", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(
        r"^(?:one\s+of\s+)?(?:these|the\s+following|following)\s+(?:hotels?|restaurants?|attractions?)\s*[:：]\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"^one\s+of\s+these\s+(?:hotels?|restaurants?|attractions?)\s*[:：]\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\s+\d+\s*$", "", text)
    return re.sub(r"^(?:and|or)\s+", "", text, flags=re.IGNORECASE).strip()


def _strip_leading_article(value: str) -> str:
    return re.sub(r"^(?:the|a|an)\s+", "", str(value or "").strip(), flags=re.IGNORECASE)


def _clean_cuisine_value(value: str) -> str:
    text = _clean_name(value)
    text = text.strip(" \"'“”")
    text = re.sub(r"^s\s+[\"'“”]?", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^(?:restaurants?\s+of\s+(?:the\s+)?(?:following\s+)?types?|of\s+(?:the\s+)?(?:following\s+)?types?)\s*[:：]?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^(?:the\s+)?(?:following\s+)?types?\s+of\s+restaurants?\s*[:：]\s*", "", text, flags=re.IGNORECASE)
    text = text.strip(" \"'“”")
    if text.casefold() == "bakery and desserts":
        return "Bakery and Desserts"
    text = re.sub(r"\s+cuisines?$", " cuisine", text, flags=re.IGNORECASE)
    aliases = {
        "asian": "Asian cuisine",
        "beijing": "Beijing cuisine",
        "cantonese": "Cantonese cuisine",
        "creative": "Creative Cuisine",
        "farmhouse": "Farmhouse cuisine",
        "fujian": "Fujian cuisine",
        "fusion": "fusion cuisine",
        "hainan": "Hainan cuisine",
        "hakka": "Hakka cuisine",
        "halal": "Halal cuisine",
        "hubei": "Hubei cuisine",
        "huizhou": "Huizhou cuisine",
        "hunan": "Hunan cuisine",
        "japanese": "Japanese cuisine",
        "jiangsu-zhejiang": "Jiangsu-Zhejiang cuisine",
        "korean": "Korean cuisine",
        "latin american": "Latin American cuisine",
        "middle eastern": "Middle Eastern cuisine",
        "northeastern chinese": "Northeastern Chinese cuisine",
        "northwestern chinese": "Northwestern Chinese cuisine",
        "other chinese": "Other Chinese Cuisine",
        "shandong": "Shandong Cuisine",
        "shanghai": "Shanghai cuisine",
        "sichuan": "Sichuan cuisine",
        "southeast asian": "Southeast Asian cuisine",
        "taiwanese": "Taiwanese cuisine",
        "tibetan": "Tibetan cuisine",
        "vegetarian": "Vegetarian cuisine",
        "western": "Western cuisine",
        "xinjiang": "Xinjiang cuisine",
        "yunnan": "Yunnan cuisine",
    }
    cleaned = text.strip()
    return aliases.get(cleaned.casefold(), cleaned)


def _canonical_attraction_type_value(value: str) -> str:
    text = re.sub(r"^(?:a|an|any|the)\s+", "", _clean_name(value), flags=re.IGNORECASE)
    extracted = _extract_known_attraction_types(text)
    if len(extracted) == 1 and _norm_type_text(text) == _norm_type_text(extracted[0]):
        return extracted[0]
    return text


def _prune_redundant_attraction_type_values(values: List[str]) -> List[str]:
    keys = {_norm_type_text(value) for value in values}
    pruned = list(values)
    if _norm_type_text("Amusement Park/Sports Entertainment") in keys:
        pruned = [
            value
            for value in pruned
            if _norm_type_text(value) not in {_norm_type_text("amusement park"), _norm_type_text("sports entertainment"), _norm_type_text("park")}
        ]
    if _norm_type_text("Art Museum") in {_norm_type_text(value) for value in pruned}:
        pruned = [value for value in pruned if _norm_type_text(value) != _norm_type_text("museum")]
    seen = set()
    result: List[str] = []
    for value in pruned:
        key = _norm_type_text(value)
        if key in seen:
            continue
        seen.add(key)
        result.append(value)
    return result


def _strip_following_negative_clause(value: str) -> str:
    return re.split(
        r"(?:,\s*)?(?:and\s+)?(?:we\s+|i\s+)?(?:do\s+not|don't|dont|avoid|not\s+want|no\s+)\b",
        str(value or ""),
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip(" .,:;")


def _strip_trailing_connectors(value: str) -> str:
    text = str(value or "")
    text = re.split(
        r"(?:\s+-\s+(?:want|wish|hope|prefer|would\s+like|do\s+not|we|i|total|overall|budget|the\s+budget|sightseeing|accommodation|hotel|restaurant|inter[-\s]?city|intra[-\s]?city)\b|(?:,\s*)?(?:and\s+)?(?:we\s+|i\s+)?(?:also\s+)?(?:want|wish|hope|prefer|would\s+like)\s+to\s+(?:visit|try|stay)\b|(?:,\s*)?and\s+if\b|(?:,\s*)?and\s+(?:an?\s+)?(?:inter[-\s]?city|intra[-\s]?city|inner[-\s]?city|cross[-\s]?city|total|overall|accommodation|hotel|restaurant|sightseeing|transport)\b(?=[^,.;]*\bbudget\b)|(?:,\s*)?and\s+we\s+(?:also\s+)?(?:want|wish|hope|prefer|would\s+like|do\s+not)\b|(?:,\s*)?and\s+also\s+(?:want|wish|hope|prefer|would\s+like|do\s+not)\b|\s+(?:with|and\s+stay|and\s+visit|and\s+return|for\s+transportation)\b)",
        text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    return text.strip(" .,:;")


def _sentence_for_match(text: str, match: Any) -> str:
    source = str(text or "")
    start = source.rfind(".", 0, match.start())
    line = source.rfind("\n", 0, match.start())
    semicolon = source.rfind(";", 0, match.start())
    start = max(start, line, semicolon)
    match_end = match.end()
    trimmed_end = match_end
    while trimmed_end > match.start() and source[trimmed_end - 1] in " \t":
        trimmed_end -= 1
    if trimmed_end > match.start() and source[trimmed_end - 1] in ".;\n":
        end = trimmed_end - 1
    else:
        end_candidates = [
            idx
            for idx in (
                source.find(".", match_end),
                source.find("\n", match_end),
                source.find(";", match_end),
            )
            if idx != -1
        ]
        end = min(end_candidates) if end_candidates else len(source)
    return source[start + 1 : end].strip(" -\t")


def _first(mapping: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        value = mapping.get(key)
        if value not in (None, ""):
            return value
    return ""


def _clean(value: Any) -> str:
    return str(value or "").strip()


def _int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _parse_days(text: str) -> int:
    match = re.search(r"([0-9]+)\s*(?:day|days)", str(text or "").casefold())
    if match:
        return max(1, int(match.group(1)))
    return 1


def _looks_like_requirement(text: str) -> bool:
    lowered = str(text or "").casefold()
    return any(token in lowered for token in ("require", "must", "want", "avoid", "budget", "under", "between", "either", "or"))


__all__ = ["ORACLE_KEYS", "parse_query", "parse_task", "parse_task_query"]
