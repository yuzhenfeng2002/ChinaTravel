"""Lightweight entity resolver over V2 candidate pools."""

import difflib
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from ..core.ir import CandidatePool


@dataclass
class EntityMatch:
    requested_name: str
    matched_name: str = ""
    entity_type: str = ""
    score: float = 0.0
    candidate: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "requested_name": self.requested_name,
            "matched_name": self.matched_name,
            "entity_type": self.entity_type,
            "score": self.score,
            "candidate": dict(self.candidate or {}),
        }


class EntityResolver:
    def __init__(self, pool: CandidatePool):
        self.pool = pool

    def resolve(self, name: str, entity_type: str) -> EntityMatch:
        records = list(_records_for_type(self.pool, entity_type))
        requested = _normalize(name)
        if not requested:
            return EntityMatch(str(name or ""), entity_type=entity_type)
        best = None
        best_score = 0.0
        for record in records:
            candidate_name = _candidate_name(record)
            score = 1.0 if _normalize(candidate_name) == requested else difflib.SequenceMatcher(None, requested, _normalize(candidate_name)).ratio()
            if score > best_score:
                best = record
                best_score = score
        return EntityMatch(
            requested_name=str(name or ""),
            matched_name=_candidate_name(best or {}),
            entity_type=entity_type,
            score=float(best_score),
            candidate=dict(best or {}) if best else None,
        )

    def resolve_many(self, names: Sequence[str], entity_type: str) -> List[EntityMatch]:
        return [self.resolve(name, entity_type) for name in names]


def _records_for_type(pool: CandidatePool, entity_type: str) -> Iterable[Mapping[str, Any]]:
    if entity_type == "hotel":
        return pool.hotel_options
    if entity_type == "restaurant":
        return pool.restaurant_options
    if entity_type == "attraction":
        return pool.attraction_options
    if entity_type == "intercity":
        return pool.intercity_options
    return []


def _candidate_name(record: Mapping[str, Any]) -> str:
    for key in ("name", "position", "hotelname_en", "attraction_name", "restaurant_name"):
        value = record.get(key)
        if value:
            return str(value).strip()
    return ""


def _normalize(value: Any) -> str:
    return "".join(ch for ch in str(value or "").casefold() if ch.isalnum())


__all__ = ["EntityMatch", "EntityResolver"]
