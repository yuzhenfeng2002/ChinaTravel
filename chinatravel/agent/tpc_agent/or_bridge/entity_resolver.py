"""Deterministic entity resolution for exact-name TPC constraints."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from .ir import CandidatePool, ConstraintKind, Operator, TaskIR
from .utils import clean_text


@dataclass
class ResolvedEntity:
    requested_name: str
    matched_name: str
    entity_type: str
    match_type: str
    confidence: float
    candidate_object: Optional[dict]
    reason: str
    candidates_considered: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        value = asdict(self)
        if isinstance(self.candidate_object, Mapping):
            value["candidate_object"] = dict(self.candidate_object)
        return value


class EntityResolver:
    """Resolve requested names to environment candidate names without invention."""

    def __init__(self, task: TaskIR, pool: CandidatePool):
        self.task = task
        self.pool = pool

    @staticmethod
    def normalize_name(s: str) -> str:
        text = unicodedata.normalize("NFKC", clean_text(s)).casefold()
        text = _strip_request_noise(text)
        text = re.sub(r"[\[\]【】()（）{}<>《》\"'“”‘’]", " ", text)
        text = re.sub(r"[，,、;；:：/|]+", " ", text)
        text = re.sub(r"[\u2010-\u2015\-]+", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    @staticmethod
    def split_requested_names(text_or_values: Any) -> List[str]:
        values = _flatten_values(text_or_values)
        result: List[str] = []
        for value in values:
            text = clean_text(value)
            if not text:
                continue
            text = unicodedata.normalize("NFKC", text)
            quoted = re.findall(r"[\"“”'‘’]([^\"“”'‘’]{2,})[\"“”'‘’]", text)
            if quoted:
                result.extend(_clean_split_item(item) for item in quoted)
                continue
            text = re.sub(r"^\s*(?:[-*•]|\d+[.)、])\s*", "", text)
            text = re.sub(r"\s+(?:[-*•]|\d+[.)、])\s+", ";", text)
            text = _after_request_marker(text)
            pieces = _split_name_text(text)
            result.extend(_clean_split_item(item) for item in pieces)
        return _dedupe([item for item in result if item])

    def resolve_attraction_name(self, name: Any) -> ResolvedEntity:
        return self._resolve_one(name, "attraction", self.pool.attraction_options)

    def resolve_restaurant_name(self, name: Any) -> ResolvedEntity:
        return self._resolve_one(name, "restaurant", self.pool.restaurant_options)

    def resolve_hotel_name(self, name: Any) -> ResolvedEntity:
        return self._resolve_one(name, "hotel", self.pool.hotel_options)

    def resolve_many_required(self, task: Optional[TaskIR] = None) -> dict:
        task = task or self.task
        requested = {
            "attractions": self._required_values(task, ConstraintKind.ATTRACTION_NAME.value),
            "restaurants": self._required_values(task, ConstraintKind.RESTAURANT_NAME.value),
            "hotels": self._required_values(task, ConstraintKind.HOTEL_NAME.value),
        }
        requested["attractions"].extend(self._text_name_values(task, "attraction", required=True))
        requested["restaurants"].extend(self._text_name_values(task, "restaurant", required=True))
        requested["hotels"].extend(self._text_name_values(task, "hotel", required=True))
        return {
            "attractions": self._resolve_many(requested["attractions"], self.resolve_attraction_name),
            "restaurants": self._resolve_many(requested["restaurants"], self.resolve_restaurant_name),
            "hotels": self._resolve_many(requested["hotels"], self.resolve_hotel_name),
        }

    def resolve_forbidden(self, task: Optional[TaskIR] = None) -> dict:
        task = task or self.task
        requested = {
            "attractions": self._forbidden_values(task, ConstraintKind.ATTRACTION_NAME.value),
            "restaurants": self._forbidden_values(task, ConstraintKind.RESTAURANT_NAME.value),
            "hotels": self._forbidden_values(task, ConstraintKind.HOTEL_NAME.value),
        }
        requested["attractions"].extend(self._text_name_values(task, "attraction", required=False))
        requested["restaurants"].extend(self._text_name_values(task, "restaurant", required=False))
        requested["hotels"].extend(self._text_name_values(task, "hotel", required=False))
        return {
            "attractions": self._resolve_many(requested["attractions"], self.resolve_attraction_name),
            "restaurants": self._resolve_many(requested["restaurants"], self.resolve_restaurant_name),
            "hotels": self._resolve_many(requested["hotels"], self.resolve_hotel_name),
        }

    def _resolve_many(self, raw_values: Sequence[Any], resolver: Any) -> List[ResolvedEntity]:
        resolved: List[ResolvedEntity] = []
        seen = set()
        for raw in raw_values:
            raw_text = clean_text(raw)
            if not raw_text:
                continue
            full = resolver(raw_text)
            if _looks_like_list(raw_text) and full.match_type not in {"exact", "normalized_exact"}:
                pieces = self.split_requested_names(raw_text)
                entities = [resolver(piece) for piece in pieces] or [full]
            elif full.match_type != "unresolved" and full.matched_name:
                pieces = [raw_text]
                entities = [full]
            else:
                pieces = self.split_requested_names(raw_text)
                entities = [resolver(piece) for piece in pieces] or [full]
            for entity in entities:
                key = (
                    entity.entity_type,
                    self.normalize_name(entity.requested_name),
                    self.normalize_name(entity.matched_name),
                    entity.match_type,
                )
                if key in seen:
                    continue
                seen.add(key)
                resolved.append(entity)
        return resolved

    def _resolve_one(
        self,
        name: Any,
        entity_type: str,
        records: Sequence[Mapping[str, Any]],
    ) -> ResolvedEntity:
        requested = clean_text(name)
        candidates = [_candidate_name(record) for record in records]
        considered = candidates[:40]
        if not requested:
            return ResolvedEntity("", "", entity_type, "unresolved", 0.0, None, "empty_request", considered)

        exact = [record for record in records if _candidate_name(record) == requested]
        if len(exact) == 1:
            return _resolved(requested, entity_type, exact[0], "exact", 1.0, "exact_environment_name", considered)
        if len(exact) > 1:
            return _ambiguous(requested, entity_type, exact, "multiple_exact_matches", considered)

        target = self.normalize_name(requested)
        normalized = [record for record in records if self.normalize_name(_candidate_name(record)) == target]
        if len(normalized) == 1:
            return _resolved(requested, entity_type, normalized[0], "normalized_exact", 0.98, "normalized_exact_environment_name", considered)
        if len(normalized) > 1:
            return _ambiguous(requested, entity_type, normalized, "multiple_normalized_matches", considered)

        contains = []
        for record in records:
            candidate_norm = self.normalize_name(_candidate_name(record))
            if not target or not candidate_norm:
                continue
            short, long = sorted((target, candidate_norm), key=len)
            if len(short) < 4:
                continue
            if short in long and len(short) / max(1, len(long)) >= 0.45:
                contains.append(record)
        if len(contains) == 1:
            return _resolved(requested, entity_type, contains[0], "contains", 0.92, "unique_safe_contains_match", considered)
        if len(contains) > 1:
            return _ambiguous(requested, entity_type, contains, "multiple_contains_matches", considered)

        scored = []
        for record in records:
            candidate_norm = self.normalize_name(_candidate_name(record))
            if not candidate_norm:
                continue
            score = SequenceMatcher(None, target, candidate_norm).ratio()
            scored.append((score, record))
        scored.sort(key=lambda item: item[0], reverse=True)
        if scored and scored[0][0] >= 0.94:
            second = scored[1][0] if len(scored) > 1 else 0.0
            if scored[0][0] - second >= 0.03:
                return _resolved(
                    requested,
                    entity_type,
                    scored[0][1],
                    "fuzzy_safe",
                    round(float(scored[0][0]), 4),
                    "unique_high_confidence_fuzzy_match",
                    considered,
                )
            return _ambiguous(
                requested,
                entity_type,
                [item[1] for item in scored[:5] if item[0] >= 0.90],
                "fuzzy_match_not_unique",
                considered,
            )

        reason = "no_environment_candidate_match"
        if scored:
            reason = "best_fuzzy_score_{:.3f}_below_threshold_for_{}".format(scored[0][0], _candidate_name(scored[0][1]))
        return ResolvedEntity(requested, "", entity_type, "unresolved", 0.0, None, reason, considered)

    def _required_values(self, task: TaskIR, kind: str) -> List[Any]:
        values = []
        for constraint in task.constraints:
            if constraint.kind != kind or constraint.operator == Operator.FORBID_ANY.value:
                continue
            if _negative_text(constraint.text) or _negative_text(constraint.raw_text):
                continue
            values.extend(_flatten_values(constraint.value))
        return values

    def _forbidden_values(self, task: TaskIR, kind: str) -> List[Any]:
        values = []
        for constraint in task.constraints:
            if constraint.kind == kind and (
                constraint.operator == Operator.FORBID_ANY.value
                or _negative_text(constraint.text)
                or _negative_text(constraint.raw_text)
            ):
                values.extend(_flatten_values(constraint.value))
        return values

    def _text_name_values(self, task: TaskIR, entity_type: str, required: bool) -> List[str]:
        texts: List[str] = []
        for constraint in task.constraints:
            text = clean_text(constraint.raw_text or constraint.text)
            if not text:
                continue
            negative = _negative_text(text)
            if required == negative:
                continue
            lower = text.casefold()
            if entity_type == "restaurant" and "restaurant" in lower:
                texts.extend(_extract_after_entity_marker(text, "restaurant"))
            elif entity_type == "attraction" and ("visit" in lower or "attraction" in lower or "scenic" in lower):
                texts.extend(_extract_after_entity_marker(text, "attraction"))
            elif entity_type == "hotel" and ("hotel" in lower or "accommodation" in lower):
                if "hotel type" in lower or "hotel types" in lower or "accommodation type" in lower:
                    continue
                texts.extend(_extract_after_entity_marker(text, "hotel"))
        raw_query = task.raw_query or {}
        natural = clean_text(raw_query.get("nature_language") or task.nature_language)
        if natural:
            for line in re.split(r"[\n\r]+|\s+-\s+|\s+\d+[.)]\s+", natural):
                line = clean_text(line)
                if not line:
                    continue
                negative = _negative_text(line)
                if required == negative:
                    continue
                lower = line.casefold()
                if entity_type == "restaurant" and "restaurant" in lower:
                    texts.extend(_extract_after_entity_marker(line, "restaurant"))
                elif entity_type == "attraction" and ("visit" in lower or "attraction" in lower):
                    texts.extend(_extract_after_entity_marker(line, "attraction"))
                elif entity_type == "hotel" and "hotel" in lower and "type" not in lower:
                    texts.extend(_extract_after_entity_marker(line, "hotel"))
        return _dedupe(texts)


def _candidate_name(record: Mapping[str, Any]) -> str:
    for key in ("name", "position"):
        if record.get(key) not in (None, ""):
            return clean_text(record.get(key))
    raw = record.get("raw")
    if isinstance(raw, Mapping):
        for key in ("name", "position"):
            if raw.get(key) not in (None, ""):
                return clean_text(raw.get(key))
    return ""


def _resolved(
    requested: str,
    entity_type: str,
    record: Mapping[str, Any],
    match_type: str,
    confidence: float,
    reason: str,
    considered: Sequence[str],
) -> ResolvedEntity:
    return ResolvedEntity(
        requested_name=clean_text(requested),
        matched_name=_candidate_name(record),
        entity_type=entity_type,
        match_type=match_type,
        confidence=float(confidence),
        candidate_object=dict(record),
        reason=reason,
        candidates_considered=list(considered),
    )


def _ambiguous(
    requested: str,
    entity_type: str,
    records: Sequence[Mapping[str, Any]],
    reason: str,
    considered: Sequence[str],
) -> ResolvedEntity:
    names = [_candidate_name(record) for record in records[:8]]
    return ResolvedEntity(
        requested_name=clean_text(requested),
        matched_name="",
        entity_type=entity_type,
        match_type="unresolved",
        confidence=0.0,
        candidate_object=None,
        reason="ambiguous_{}:{}".format(reason, names),
        candidates_considered=list(considered),
    )


def _flatten_values(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, Mapping):
        return [value]
    if isinstance(value, (list, tuple, set)):
        result: List[Any] = []
        for item in value:
            result.extend(_flatten_values(item))
        return result
    return [value]


def _strip_request_noise(text: str) -> str:
    text = re.sub(r"^\s*(?:one of )?the following\s+(?:restaurants?|attractions?|hotels?)\s*", "", text)
    text = re.sub(r"^\s*(?:restaurants?|attractions?|hotels?)\s*[:：]?\s*", "", text)
    text = re.sub(r"^\s*(?:want to|would like to|try|visit|stay at|stay in)\s+", "", text)
    return text.strip()


def _after_request_marker(text: str) -> str:
    value = clean_text(text)
    markers = [
        "one of the following:",
        "one of the following",
        "following restaurants:",
        "following attractions:",
        "following hotels:",
        "restaurant:",
        "restaurants:",
        "attraction:",
        "attractions:",
        "hotel:",
        "hotels:",
        "visit ",
        "try ",
        "stay at ",
    ]
    lower = value.casefold()
    for marker in markers:
        index = lower.find(marker)
        if index >= 0:
            return value[index + len(marker):].strip(" :-:：")
    return value


def _extract_after_entity_marker(text: str, entity_type: str) -> List[str]:
    value = clean_text(text)
    lower = value.casefold()
    if entity_type == "restaurant":
        patterns = [
            r"(?:restaurant|restaurants)\s*[:：]\s*(.+)$",
            r"(?:try|eat at|dine at)\s+(?:the\s+)?(?:following\s+)?(?:restaurant|restaurants)?\s*[:：]?\s*(.+)$",
        ]
    elif entity_type == "attraction":
        patterns = [
            r"(?:attraction|attractions)\s*[:：]\s*(.+)$",
            r"(?:visit|go to)\s+(?:the\s+)?(?:following\s+)?(?:attraction|attractions)?\s*[:：]?\s*(.+)$",
        ]
    else:
        patterns = [
            r"(?:hotel|hotels|accommodation)\s*[:：]\s*(.+)$",
            r"(?:stay at|stay in)\s+(?:the\s+)?(?:following\s+)?(?:hotel|hotels)?\s*[:：]?\s*(.+)$",
        ]
    for pattern in patterns:
        match = re.search(pattern, value, flags=re.IGNORECASE)
        if match:
            return EntityResolver.split_requested_names(_truncate_following_requirement(match.group(1)))
    if entity_type == "attraction" and "want to visit" in lower:
        return EntityResolver.split_requested_names(_truncate_following_requirement(value.split("visit", 1)[-1]))
    return []


def _split_name_text(text: str) -> List[str]:
    value = clean_text(text)
    value = re.sub(r"[\n\r]+", ";", value)
    value = re.sub(r"\s*;\s*|；|、", ";", value)
    value = re.sub(r"\s*,\s*", ";", value)
    value = re.sub(r"\s+and\s+", ";", value, flags=re.IGNORECASE)
    value = re.sub(r"\s+or\s+", ";", value, flags=re.IGNORECASE)
    value = re.sub(r"\s+以及\s+|\s*和\s*|\s*与\s*", ";", value)
    return [item for item in value.split(";") if clean_text(item)]


def _looks_like_list(text: str) -> bool:
    value = clean_text(text)
    return bool(
        re.search(r"\s+and\s+|\s+or\s+|[,，;；、]|\s+\d+[.)]\s+|\s+-\s+", value, flags=re.IGNORECASE)
    )


def _truncate_following_requirement(text: str) -> str:
    value = clean_text(text)
    markers = [
        r"\s+-\s+want\s+",
        r"\s+\d+[.)]\s+",
        r"\.\s+want\s+",
        r";\s*want\s+",
        r"\s+-\s+do\s+not\s+",
        r"\.\s+do\s+not\s+",
        r";\s*do\s+not\s+",
    ]
    cut = len(value)
    lower = value.casefold()
    for marker in markers:
        match = re.search(marker, lower, flags=re.IGNORECASE)
        if match:
            cut = min(cut, match.start())
    return value[:cut].strip(" .;；-")


def _clean_split_item(text: Any) -> str:
    value = clean_text(text)
    value = re.sub(r"^\s*(?:[-*•]|\d+[.)、])\s*", "", value)
    value = re.sub(r"^\s*(?:and|or|以及|和|与)\s+", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\s+(?:and|or|以及|和|与)\s*$", "", value, flags=re.IGNORECASE)
    value = value.strip(" .。,:：;；-")
    return value


def _negative_text(text: Any) -> bool:
    lower = clean_text(text).casefold()
    return any(
        marker in lower
        for marker in (
            "do not want",
            "don't want",
            "not want",
            "avoid",
            "forbidden",
            "must not",
            "cannot",
            "不想",
            "不要",
            "避免",
        )
    )


def _dedupe(values: Iterable[str]) -> List[str]:
    seen = set()
    result = []
    for value in values:
        text = clean_text(value)
        key = EntityResolver.normalize_name(text)
        if not text or key in seen:
            continue
        seen.add(key)
        result.append(text)
    return result
