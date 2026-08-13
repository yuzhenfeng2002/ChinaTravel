"""Candidate generation and expansion for the V2 OR loop."""

from typing import Any, Dict, Iterable, List, Mapping, Optional

from ..core.ir import CandidatePool, TaskIR
from .candidate_pool import normalize_candidate_pool


SUPPORTED_DOMAINS = ("hotel", "attraction", "restaurant", "intercity")
SUPPORTED_FILTERS = (
    "name_contains",
    "required_name",
    "type_or_cuisine",
    "feature",
    "max_price",
    "near_poi",
    "open_during",
    "mode",
    "direction",
    "max_distance_km",
)


class CandidateExpander:
    def __init__(self, env_adapter: Optional[Any] = None):
        self.env_adapter = env_adapter

    def build_initial_pool(self, task: TaskIR, env_adapter: Optional[Any] = None) -> CandidatePool:
        adapter = env_adapter or self.env_adapter
        if adapter is None:
            return CandidatePool(metadata={"status": "skipped", "reason": "no_env_adapter"})
        try:
            from ...or_bridge.candidates import CandidateGenerator

            legacy_adapter = getattr(adapter, "legacy", adapter)
            generated = CandidateGenerator(legacy_adapter).generate(task)
            pool = normalize_candidate_pool(generated)
            pool.metadata.update({"status": "ok", "source": "legacy_candidate_generator"})
            return pool
        except Exception as exc:
            return CandidatePool(
                metadata={
                    "status": "error",
                    "source": "legacy_candidate_generator",
                    "error": "{}: {}".format(type(exc).__name__, exc),
                }
            )

    def expand(
        self,
        pool: CandidatePool,
        task: TaskIR,
        domain: str,
        filters: Optional[Mapping[str, Any]] = None,
        top_k: Optional[int] = 10,
        reason: str = "",
    ) -> CandidatePool:
        base = normalize_candidate_pool(pool)
        raw_filters = _normalise_filters(dict(filters or {}))
        filters = _supported_filters(raw_filters)
        before_counts = base.counts()
        domain_key = _domain_key(domain or raw_filters.get("domain"))
        logs = {
            "domain": domain_key,
            "requested_domain": domain,
            "filters_applied": dict(filters),
            "reason": reason,
            "before_counts": before_counts,
            "source": "candidate_expander",
        }

        records_by_domain: Dict[str, List[Dict[str, Any]]] = {}
        extra_records = self._fetch_domain(task, domain_key, filters)
        if not extra_records:
            extra_records = _apply_filters(base.records_for_domain(domain_key), filters, domain_key)
            logs["source"] = "existing_pool_filter"
        strict_records = _strict_name_records(extra_records, filters.get("required_name"))
        has_strict_match = bool(strict_records) or not filters.get("required_name")
        records_by_domain[domain_key] = _limit(strict_records if filters.get("required_name") else extra_records, top_k)

        if not has_strict_match and _should_try_alternate_domains(domain_key, filters):
            logs["source"] = "cross_domain_candidate_expander"
            for alternate_domain in _alternate_domains(domain_key):
                alternate_records = self._fetch_domain(task, alternate_domain, filters)
                if not alternate_records:
                    alternate_records = _apply_filters(base.records_for_domain(alternate_domain), filters, alternate_domain)
                alternate_records = _strict_name_records(alternate_records, filters.get("required_name"))
                if alternate_records:
                    records_by_domain[alternate_domain] = _limit(alternate_records, top_k)
        if not any(records_by_domain.values()) and extra_records:
            records_by_domain[domain_key] = _limit(extra_records, top_k)

        new_pool = CandidatePool(metadata={"expansion": logs})
        for records_domain, records in records_by_domain.items():
            if records:
                new_pool.set_domain(records_domain, records)
        merged = base.merge(new_pool)
        logs["added_count"] = sum(len(records) for records in records_by_domain.values())
        logs["added_by_domain"] = {records_domain: len(records) for records_domain, records in records_by_domain.items()}
        logs["resolved_domains"] = [records_domain for records_domain, records in records_by_domain.items() if records]
        logs["resolved_domain"] = logs["resolved_domains"][0] if logs["resolved_domains"] else domain_key
        logs["after_counts"] = merged.counts()
        logs["after_domain_count"] = merged.counts().get(domain_key, 0)
        merged.metadata.setdefault("expansion_logs", []).append(logs)
        return merged

    def generate_with_legacy_bridge(self, task: Any, adapter: Optional[Any] = None) -> CandidatePool:
        return self.build_initial_pool(task, env_adapter=adapter)

    def _fetch_domain(self, task: TaskIR, domain: str, filters: Mapping[str, Any]) -> List[Dict[str, Any]]:
        if self.env_adapter is None:
            return []
        try:
            if domain == "hotel":
                records = _df_records(self.env_adapter.accommodations(task.target_city))
            elif domain == "attraction":
                records = _df_records(self.env_adapter.attractions(task.target_city))
            elif domain == "restaurant":
                records = _df_records(self.env_adapter.restaurants(task.target_city))
            elif domain == "intercity":
                mode = str(filters.get("mode") or "train")
                outbound = _df_records(self.env_adapter.intercity(task.start_city, task.target_city, mode))
                for item in outbound:
                    item.setdefault("direction", "outbound")
                    item.setdefault("mode", mode)
                inbound = _df_records(self.env_adapter.intercity(task.target_city, task.start_city, mode))
                for item in inbound:
                    item.setdefault("direction", "return")
                    item.setdefault("mode", mode)
                records = outbound + inbound
            else:
                records = []
            basic_filters = {key: value for key, value in filters.items() if key not in {"near_poi", "max_distance_km"}}
            records = _apply_filters(records, basic_filters, domain)
            if domain == "hotel":
                records = self._filter_near_poi(task, records, filters)
            return records
        except Exception:
            return []

    def _filter_near_poi(self, task: TaskIR, records: List[Dict[str, Any]], filters: Mapping[str, Any]) -> List[Dict[str, Any]]:
        poi = str(filters.get("near_poi") or "").strip()
        if not poi:
            return records
        try:
            max_distance = float(filters.get("max_distance_km")) if filters.get("max_distance_km") not in (None, "") else None
        except (TypeError, ValueError):
            max_distance = None
        scored: List[Dict[str, Any]] = []
        for record in records:
            name = _candidate_name(record)
            if not name:
                continue
            try:
                distance = self.env_adapter.poi_distance(task.target_city, poi, name, mode="walk")
            except Exception:
                distance = None
            try:
                distance_value = float(distance)
            except (TypeError, ValueError):
                continue
            if max_distance is not None and distance_value > max_distance:
                continue
            item = dict(record)
            item["near_poi"] = poi
            item["distance_to_near_poi"] = distance_value
            item["max_distance_km"] = max_distance
            scored.append(item)
        return sorted(scored, key=lambda item: float(item.get("distance_to_near_poi", 10**9)))


def _df_records(value: Any) -> List[Dict[str, Any]]:
    if value is None:
        return []
    if hasattr(value, "to_dict"):
        try:
            return [dict(item) for item in value.to_dict("records")]
        except TypeError:
            pass
    if isinstance(value, list):
        return [dict(item) for item in value if isinstance(item, Mapping)]
    if isinstance(value, Mapping):
        return [dict(value)]
    return []


def _supported_filters(filters: Mapping[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in dict(filters or {}).items() if key in SUPPORTED_FILTERS and value not in (None, "", [])}


def _normalise_filters(filters: Dict[str, Any]) -> Dict[str, Any]:
    type_value = filters.pop("type", None)
    if type_value and not filters.get("type_or_cuisine"):
        filters["type_or_cuisine"] = type_value
    required_name = filters.get("required_name")
    type_or_cuisine = filters.get("type_or_cuisine")
    if required_name and type_or_cuisine and _norm_name(required_name) == _norm_name(type_or_cuisine):
        filters.pop("required_name", None)
    return filters


def _limit(records: List[Dict[str, Any]], top_k: Optional[int]) -> List[Dict[str, Any]]:
    if top_k is None:
        return list(records)
    return list(records)[: max(0, int(top_k))]


def _strict_name_records(records: List[Dict[str, Any]], required_name: Any) -> List[Dict[str, Any]]:
    if not required_name:
        return list(records)
    return [record for record in records if _strict_name_match(_candidate_name(record), required_name)]


def _candidate_name(record: Mapping[str, Any]) -> str:
    for key in ("name", "position", "hotelname_en", "hotelName", "attraction_name", "restaurant_name"):
        value = record.get(key)
        if value not in (None, ""):
            return str(value)
    raw = record.get("raw")
    if isinstance(raw, Mapping):
        for key in ("name", "position", "hotelname_en", "hotelName", "attraction_name", "restaurant_name"):
            value = raw.get(key)
            if value not in (None, ""):
                return str(value)
    return ""


def _strict_name_match(item: Any, target: Any) -> bool:
    item_norm = _norm_name(item)
    target_norm = _norm_name(target)
    if not item_norm or not target_norm:
        return False
    if item_norm == target_norm:
        return True
    if _token_signature(item) == _token_signature(target):
        return True
    shorter = min(len(item_norm), len(target_norm))
    longer = max(len(item_norm), len(target_norm))
    return shorter >= 10 and (item_norm in target_norm or target_norm in item_norm) and (shorter / float(longer)) >= 0.85


def _norm_name(value: Any) -> str:
    return "".join(ch for ch in str(value or "").casefold() if ch.isalnum())


def _token_signature(value: Any) -> tuple:
    tokens = []
    current = []
    for char in str(value or "").casefold():
        if char.isalnum():
            current.append(char)
        elif current:
            tokens.append("".join(current))
            current = []
    if current:
        tokens.append("".join(current))
    return tuple(sorted(token for token in tokens if len(token) > 1))


def _should_try_alternate_domains(domain: str, filters: Mapping[str, Any]) -> bool:
    return domain in {"hotel", "attraction", "restaurant"} and bool(filters.get("required_name") or filters.get("name_contains"))


def _alternate_domains(domain: str) -> List[str]:
    return [item for item in ("restaurant", "attraction", "hotel") if item != domain]


def _apply_filters(records: Iterable[Mapping[str, Any]], filters: Mapping[str, Any], domain: str = "") -> List[Dict[str, Any]]:
    temp_pool = CandidatePool()
    domain_key = _domain_key(domain) or "hotel"
    temp_pool.set_domain(domain_key, records)
    result: List[Dict[str, Any]] = []
    for variant in _filter_variants(filters):
        result.extend(temp_pool.filtered(domain_key, variant))
    return _dedupe_records(result)


def _filter_variants(filters: Mapping[str, Any]) -> List[Dict[str, Any]]:
    filters = dict(filters or {})
    variants = [filters]
    for key in ("type_or_cuisine", "feature"):
        value = filters.get(key)
        for alias in _property_aliases(value):
            if alias == value:
                continue
            variant = dict(filters)
            variant[key] = alias
            variants.append(variant)
    return variants


def _property_aliases(value: Any) -> List[str]:
    text = str(value or "").strip()
    if not text:
        return []
    aliases = {
        "cultural landscape": ["Cultural Landscape", "Cultural Attractions"],
        "cultural landscapes": ["Cultural Landscape", "Cultural Attractions"],
        "cultural attractions": ["Cultural Attractions", "Cultural Landscape"],
        "cafe": ["cafe", "coffee shop"],
        "cafes": ["cafe", "coffee shop"],
        "coffee shop": ["coffee shop", "cafe"],
        "red tourism site": ["Red tourism sites"],
        "red tourism sites": ["Red tourism sites"],
    }
    values = aliases.get(text.casefold(), [text])
    return [item for index, item in enumerate(values) if item and item not in values[:index]]


def _dedupe_records(records: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    result: List[Dict[str, Any]] = []
    for record in records or []:
        key = (
            str(record.get("id") or record.get("TrainID") or record.get("FlightID") or ""),
            _norm_name(_candidate_name(record)),
            str(record.get("direction") or ""),
            str(record.get("mode") or record.get("type") or ""),
        )
        if key in seen:
            continue
        seen.add(key)
        result.append(dict(record))
    return result


def _domain_key(domain: str) -> str:
    text = str(domain or "").strip().casefold()
    if text in {"hotel", "hotels", "accommodation", "accommodations"}:
        return "hotel"
    if text in {"attraction", "attractions"}:
        return "attraction"
    if text in {"restaurant", "restaurants", "meal", "meals"}:
        return "restaurant"
    if text in {"intercity", "train", "airplane", "flight"}:
        return "intercity"
    return text


__all__ = ["CandidateExpander", "SUPPORTED_DOMAINS", "SUPPORTED_FILTERS"]
