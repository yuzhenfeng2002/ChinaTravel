"""Structured logging helpers for the V2 OR loop."""

import json
import logging as py_logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from . import serialization


logger = py_logging.getLogger(__name__)


@dataclass
class LoopLog:
    uid: str = ""
    status: str = "started"
    events: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_event(self, name: str, **payload: Any) -> None:
        event = {"name": name}
        event.update(serialization.to_dict(payload))
        self.events.append(event)

    def to_dict(self) -> Dict[str, Any]:
        return serialization.to_dict(self)


def write_json_log(path: str, payload: Any) -> bool:
    """Best-effort JSON log writer.

    Returns a boolean rather than raising so callers can decide how visible log
    failures should be.
    """

    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(serialization.to_dict(payload), handle, ensure_ascii=False, indent=2)
        return True
    except Exception as exc:  # pragma: no cover - logging must remain best effort.
        logger.warning("failed to write OR loop log %s: %s", path, exc)
        return False


__all__ = ["LoopLog", "write_json_log"]
