"""Lightweight hard-logic parser for V2 TaskIR constraints."""

import ast
import re
from typing import Any, Iterable, List

from ..core.ir import ConstraintIR


_VAR_TO_KIND = {
    "total_cost": "budget_total",
    "inter_city_transportation_cost": "budget_intercity",
    "inner_city_transportation_cost": "innercity_budget",
    "accommodation_cost": "budget_hotel",
    "restaurant_cost": "budget_restaurant",
    "attraction_cost": "budget_attraction",
    "accommodation_name_set": "hotel_name",
    "accommodation_type_set": "hotel_feature",
    "attraction_name_set": "attraction_name",
    "attraction_type_set": "attraction_type",
    "restaurant_name_set": "restaurant_name",
    "restaurant_type_set": "restaurant_cuisine",
    "inner_city_transportation_set": "innercity_mode",
    "inter_city_transportation_set": "intercity_mode",
}


def parse_hard_logic(hard_logic_py: Any, backbone_llm: Any = None) -> List[ConstraintIR]:
    """Parse known hard-logic snippets without executing them."""

    _ = backbone_llm
    constraints = []
    for raw in _items(hard_logic_py):
        constraints.extend(_parse_one(raw))
    return constraints


def _items(value: Any) -> Iterable[str]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, (list, tuple)):
                return [str(item) for item in parsed]
        except Exception:
            pass
        return [text]
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value]
    return [str(value)]


def _parse_one(text: str) -> List[ConstraintIR]:
    text = str(text or "").strip()
    if not text:
        return []

    position = _activity_position(text)
    duration = _activity_duration(text)
    if position and duration:
        return [
            ConstraintIR(
                kind="visit_duration",
                operator="require_all",
                value={"poi": position, "minutes": duration},
                text=text,
                raw_text=text,
                source="hard_logic_py",
                confidence=0.8,
            )
        ]

    window = _activity_window(text, position)
    if position and window:
        return [
            ConstraintIR(
                kind="visit_time_window",
                operator="require_all",
                value=window,
                text=text,
                raw_text=text,
                source="hard_logic_py",
                confidence=0.8,
            )
        ]

    order = _activity_order(text)
    if order:
        return [
            ConstraintIR(
                kind="visit_order",
                operator="before",
                value=order,
                text=text,
                raw_text=text,
                source="hard_logic_py",
                confidence=0.78,
            )
        ]

    budget = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*<=\s*([0-9]+(?:\.[0-9]+)?)", text)
    if budget:
        name, amount = budget.groups()
        return [
            ConstraintIR(
                kind=_VAR_TO_KIND.get(name, "unknown"),
                operator="leq",
                value=float(amount),
                text=text,
                raw_text=text,
                source="hard_logic_py",
                confidence=0.75,
            )
        ]

    constraints: List[ConstraintIR] = []
    for variable, kind in _VAR_TO_KIND.items():
        if variable in text:
            operator = _set_operator(text)
            values = _set_values(text)
            constraints.append(
                ConstraintIR(
                    kind=kind,
                    operator=operator,
                    value=values or text,
                    text=text,
                    raw_text=text,
                    source="hard_logic_py",
                    confidence=0.6,
                )
            )
    if constraints:
        return constraints

    return [
        ConstraintIR(
            kind="unknown",
            operator="unknown",
            value=text,
            text=text,
            raw_text=text,
            source="hard_logic_py",
            confidence=0.2,
        )
    ]


def _set_operator(text: str) -> str:
    compact = re.sub(r"\s+", "", text)
    if "result=not(" in compact or "not({" in compact or "!=" in compact:
        return "forbid_any"
    if "<=" in compact:
        return "require_all"
    if "&" in compact:
        return "require_any"
    return "require_any"


def _set_values(text: str) -> List[str]:
    values: List[str] = []
    for body in re.findall(r"\{([^{}]*)\}", text):
        for match in re.finditer(r"(['\"])(.*?)\1", body):
            value = match.group(2).strip()
            if value:
                values.append(value)
    if values:
        return values
    return re.findall(r"['\"]([^'\"]+)['\"]", text)


def _activity_position(text: str) -> str:
    match = re.search(
        r"activity_position\(activity\)\s*==\s*(['\"])(.*?)(?<!\\)\1\s*:",
        str(text or ""),
        flags=re.DOTALL,
    )
    if match:
        return match.group(2).strip()
    for line in text.splitlines():
        position = _activity_position_from_line(line)
        if position:
            return position
    return ""


def _activity_duration(text: str) -> int:
    match = re.search(r"activity_time\(activity\)\s*>=\s*([0-9]+(?:\.[0-9]+)?)", text)
    if not match:
        return 0
    try:
        return int(round(float(match.group(1))))
    except (TypeError, ValueError):
        return 0


def _activity_window(text: str, position: str) -> dict:
    if not position:
        return {}
    start_match = re.search(r"activity_start_time\(activity\)\s*<=\s*(['\"])([0-2]?\d:[0-5]\d)\1", text)
    end_match = re.search(r"activity_end_time\(activity\)\s*>=\s*(['\"])([0-2]?\d:[0-5]\d)\1", text)
    value = {"poi": position}
    if start_match and end_match:
        value["start"] = start_match.group(2)
        value["end"] = end_match.group(2)
    elif start_match:
        value["arrive"] = {"relation": "no_later_than", "time": start_match.group(2)}
    elif end_match:
        value["leave"] = {"relation": "no_earlier_than", "time": end_match.group(2)}
    return value if len(value) > 1 else {}


def _activity_order(text: str) -> dict:
    if "idx_activity0<idx_activity1" not in re.sub(r"\s+", "", text):
        return {}
    values = {}
    lines = str(text or "").splitlines()
    for index, line in enumerate(lines):
        name = _activity_position_from_line(line)
        if not name:
            continue
        for follow in lines[index + 1 : index + 4]:
            match = re.search(r"idx_activity([01])\s*=\s*i", follow)
            if match:
                values[match.group(1)] = name
                break
    if len(values) < 2:
        return {}
    before = values.get("0")
    after = values.get("1")
    return {"before": before, "after": after} if before and after else {}


def _activity_position_from_line(line: str) -> str:
    if "activity_position(activity)" not in line or "==" not in line:
        return ""
    match = re.search(r"activity_position\(activity\)\s*==\s*(['\"])(.*?)(?<!\\)\1\s*:", line)
    if match:
        return match.group(2).strip()
    rhs = line.split("==", 1)[1].strip()
    if rhs.endswith(":"):
        rhs = rhs[:-1].strip()
    if len(rhs) >= 2 and rhs[0] in {"'", '"'} and rhs[-1] == rhs[0]:
        rhs = rhs[1:-1]
    return rhs.strip()


__all__ = ["parse_hard_logic"]
