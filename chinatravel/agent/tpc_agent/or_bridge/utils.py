"""Shared helpers for the TPC OR bridge."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, is_dataclass
from enum import Enum
from typing import Any, Dict, Iterable, List, Optional


def clean_text(text: Any) -> str:
    """Normalize whitespace while preserving original casing."""

    if text is None:
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


def normalize_token(text: Any) -> str:
    """Normalize a label for loose comparisons."""

    return clean_text(text).casefold()


def coerce_int(value: Any, default: int = 0) -> int:
    if value is None or value == "":
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        match = re.search(r"\d+", str(value))
        return int(match.group(0)) if match else default


def coerce_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        match = re.search(r"\d+(?:\.\d+)?", str(value).replace(",", ""))
        return float(match.group(0)) if match else default


def ensure_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def make_id(prefix: str, index: int) -> str:
    return "{}_{}".format(prefix, index)


def first_present(mapping: Dict[str, Any], keys: Iterable[str], default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] not in (None, ""):
            return mapping[key]
    return default


def to_jsonable(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return to_jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    return value


def dumps_json(value: Any, **kwargs: Any) -> str:
    options = {"ensure_ascii": False, "indent": 2, "sort_keys": True}
    options.update(kwargs)
    return json.dumps(to_jsonable(value), **options)
