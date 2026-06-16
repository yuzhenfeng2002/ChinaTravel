"""Conservative natural-language regex parser for V2 constraints."""

import re
from typing import Any, List, Mapping

from ..core.ir import ConstraintIR


_NUMBER = r"([0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?)"


def parse_nl_constraints(text: str, query: Mapping[str, Any] = None) -> List[ConstraintIR]:
    _ = query
    text = str(text or "").strip()
    if not text:
        return []

    constraints = []
    constraints.extend(_budget_constraints(text))
    constraints.extend(_mode_constraints(text))
    constraints.extend(_time_window_constraints(text))
    if not constraints and _looks_like_requirement(text):
        constraints.append(
            ConstraintIR(
                kind="unknown",
                operator="unknown",
                value=text,
                text=text,
                raw_text=text,
                source="nature_language_regex",
                confidence=0.2,
            )
        )
    return constraints


def _budget_constraints(text: str) -> List[ConstraintIR]:
    result = []
    lowered = text.casefold()
    patterns = [
        ("budget_total", r"(?:total|overall|whole trip).{0,30}(?:under|below|less than|no more than|<=)\s*" + _NUMBER),
        ("budget_hotel", r"(?:hotel|accommodation).{0,30}(?:under|below|less than|no more than|<=)\s*" + _NUMBER),
        ("budget_restaurant", r"(?:restaurant|meal|food).{0,30}(?:under|below|less than|no more than|<=)\s*" + _NUMBER),
        ("budget_attraction", r"(?:attraction|ticket).{0,30}(?:under|below|less than|no more than|<=)\s*" + _NUMBER),
        ("budget_intercity", r"(?:intercity|train|flight|airplane).{0,30}(?:under|below|less than|no more than|<=)\s*" + _NUMBER),
        ("innercity_budget", r"(?:inner.?city|local transport|taxi|metro).{0,30}(?:under|below|less than|no more than|<=)\s*" + _NUMBER),
    ]
    for kind, pattern in patterns:
        for match in re.finditer(pattern, lowered):
            amount = float(match.group(1).replace(",", ""))
            result.append(
                ConstraintIR(
                    kind=kind,
                    operator="leq",
                    value=amount,
                    text=match.group(0),
                    raw_text=match.group(0),
                    source="nature_language_regex",
                    confidence=0.55,
                )
            )
    return result


def _mode_constraints(text: str) -> List[ConstraintIR]:
    lowered = text.casefold()
    result = []
    for mode in ("taxi", "metro", "walk", "bus"):
        if "no {}".format(mode) in lowered or "avoid {}".format(mode) in lowered:
            result.append(ConstraintIR("innercity_mode", "forbid_any", mode, source="nature_language_regex", confidence=0.5))
        elif "by {}".format(mode) in lowered or "use {}".format(mode) in lowered:
            result.append(ConstraintIR("innercity_mode", "require_any", mode, source="nature_language_regex", confidence=0.45))
    for mode in ("train", "airplane", "flight"):
        canonical = "airplane" if mode == "flight" else mode
        if "no {}".format(mode) in lowered or "avoid {}".format(mode) in lowered:
            result.append(ConstraintIR("intercity_mode", "forbid_any", canonical, source="nature_language_regex", confidence=0.5))
        elif "by {}".format(mode) in lowered or "use {}".format(mode) in lowered:
            result.append(ConstraintIR("intercity_mode", "require_any", canonical, source="nature_language_regex", confidence=0.45))
    directional_patterns = (
        ("forbid_any", "outbound", "airplane", r"(?:do\s+not|don't|dont|avoid|not\s+want\s+to)\s+(?:want\s+to\s+)?(?:fly|take\s+(?:an?\s+)?(?:airplane|flight|plane))\s+(?:to|towards?)\s+(?:the\s+)?(?:destination|target|city)"),
        ("forbid_any", "outbound", "train", r"(?:do\s+not|don't|dont|avoid|not\s+want\s+to)\s+(?:want\s+to\s+)?take\s+(?:a\s+)?train\s+(?:to|towards?)\s+(?:the\s+)?(?:destination|target|city)"),
        ("forbid_any", "return", "airplane", r"(?:do\s+not|don't|dont|avoid|not\s+want\s+to)\s+(?:want\s+to\s+)?(?:fly|take\s+(?:an?\s+)?(?:airplane|flight|plane))\s+(?:back|for\s+the\s+return|to\s+return|on\s+return)"),
        ("forbid_any", "return", "train", r"(?:do\s+not|don't|dont|avoid|not\s+want\s+to)\s+(?:want\s+to\s+)?take\s+(?:a\s+)?train\s+(?:back|for\s+the\s+return|to\s+return|on\s+return)"),
        ("require_any", "outbound", "airplane", r"(?:want|wish|hope|prefer|would\s+like)\s+to\s+(?:fly|take\s+(?:an?\s+)?(?:airplane|flight|plane))\s+(?:to|towards?)\s+(?:the\s+)?(?:destination|target|city)"),
        ("require_any", "outbound", "train", r"(?:want|wish|hope|prefer|would\s+like)\s+to\s+take\s+(?:a\s+)?train\s+(?:to|towards?)\s+(?:the\s+)?(?:destination|target|city)"),
        ("require_any", "return", "airplane", r"(?:want|wish|hope|prefer|would\s+like)\s+to\s+(?:fly|take\s+(?:an?\s+)?(?:airplane|flight|plane))\s+(?:back|for\s+the\s+return|to\s+return|on\s+return)"),
        ("require_any", "return", "train", r"(?:want|wish|hope|prefer|would\s+like)\s+to\s+take\s+(?:a\s+)?train\s+(?:back|for\s+the\s+return|to\s+return|on\s+return)"),
    )
    for operator, scope, mode, pattern in directional_patterns:
        if re.search(pattern, text, flags=re.IGNORECASE):
            result.append(
                ConstraintIR(
                    "intercity_mode",
                    operator,
                    {scope: mode},
                    scope=scope,
                    source="nature_language_regex",
                    confidence=0.82,
                )
            )
    return result


def _time_window_constraints(text: str) -> List[ConstraintIR]:
    result = []
    for match in re.finditer(r"([A-Za-z0-9\u4e00-\u9fff .'-]{2,80})\s+(?:between|from)\s+([0-2]?\d:[0-5]\d)\s+(?:and|to)\s+([0-2]?\d:[0-5]\d)", text):
        result.append(
            ConstraintIR(
                kind="visit_time_window",
                operator="require_all",
                value={"poi": match.group(1).strip(), "start": match.group(2), "end": match.group(3)},
                text=match.group(0),
                raw_text=match.group(0),
                source="nature_language_regex",
                confidence=0.5,
            )
        )
    return result


def _looks_like_requirement(text: str) -> bool:
    lowered = text.casefold()
    return any(token in lowered for token in ("must", "require", "avoid", "under", "budget", "between", "either", "or"))


__all__ = ["parse_nl_constraints"]
