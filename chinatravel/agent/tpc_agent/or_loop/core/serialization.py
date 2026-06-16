"""Lightweight serialization helpers for the TPCAgent V2 OR loop.

This module intentionally imports only the Python standard library. It is safe
for parser/core imports and must not grow dependencies on environment, solver,
LLM, or evaluator packages.
"""

import dataclasses
from enum import Enum
from typing import Any, Mapping, MutableMapping, get_args, get_origin


def to_dict(value: Any) -> Any:
    """Convert dataclasses, enums, mappings, and sequences into JSONable data."""

    if dataclasses.is_dataclass(value):
        return {
            field.name: to_dict(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): to_dict(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_dict(item) for item in value]
    return value


def from_dict(cls: Any, data: Any) -> Any:
    """Construct a dataclass instance from a mapping.

    The implementation is deliberately small. It handles the container shapes
    used by the V2 IR and otherwise preserves values as-is.
    """

    if data is None:
        return None
    if not dataclasses.is_dataclass(cls):
        return _coerce_value(cls, data)
    if not isinstance(data, Mapping):
        raise TypeError("from_dict expected a mapping for {}".format(cls))

    kwargs = {}
    for field in dataclasses.fields(cls):
        if field.name not in data:
            continue
        kwargs[field.name] = _coerce_value(field.type, data[field.name])
    return cls(**kwargs)


def update_dict(target: MutableMapping[str, Any], **values: Any) -> MutableMapping[str, Any]:
    """Set non-None values on a mutable mapping and return it."""

    for key, value in values.items():
        if value is not None:
            target[key] = to_dict(value)
    return target


def _coerce_value(expected_type: Any, value: Any) -> Any:
    if value is None or expected_type is Any:
        return value

    origin = get_origin(expected_type)
    args = get_args(expected_type)

    if origin is list:
        item_type = args[0] if args else Any
        return [_coerce_value(item_type, item) for item in value or []]
    if origin is tuple:
        item_type = args[0] if args else Any
        return tuple(_coerce_value(item_type, item) for item in value or [])
    if origin is dict:
        value_type = args[1] if len(args) > 1 else Any
        return {
            str(key): _coerce_value(value_type, item)
            for key, item in dict(value or {}).items()
        }
    if origin is not None and str(origin) == "typing.Union":
        concrete = [arg for arg in args if arg is not type(None)]
        if not concrete:
            return value
        return _coerce_value(concrete[0], value)

    try:
        if isinstance(expected_type, type) and issubclass(expected_type, Enum):
            return value if isinstance(value, expected_type) else expected_type(value)
    except TypeError:
        pass

    if dataclasses.is_dataclass(expected_type) and isinstance(value, Mapping):
        return from_dict(expected_type, value)

    return value
