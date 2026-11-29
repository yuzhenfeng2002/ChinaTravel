"""Database access for the edit stage: name lookup, activity construction,
opening hours, candidate lists for the prompt, and the query operation."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ..tools.activity_utils import make_activity
from ..tools.base import ToolContext
from ..tools import final_repair as _fr
from .plan_ops import DEFAULT_MINUTES, MEAL_TYPES, kind_of, norm, to_min, fmt

_DOMAIN = {"attraction": "attraction", "accommodation": "hotel", "hotel": "hotel"}


def domain_for(kind: str) -> str:
    return "restaurant" if kind in MEAL_TYPES or kind == "restaurant" else _DOMAIN.get(kind, kind)


def _get(record: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if isinstance(record, Mapping) and record.get(key) not in (None, ""):
            return record.get(key)
    raw = record.get("raw") if isinstance(record, Mapping) else None
    if isinstance(raw, Mapping):
        for key in keys:
            if raw.get(key) not in (None, ""):
                return raw.get(key)
    return None


def _float(value: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


class Catalog:
    def __init__(self, context: ToolContext):
        self.context = context
        self.task = context.task
        self.city = str(getattr(context.task, "target_city", "") or "")
        self.people = max(1, int(getattr(context.task, "people_number", 1) or 1))
        self._records: Dict[str, List[Mapping[str, Any]]] = {}
        self._by_name: Dict[Tuple[str, str], Optional[Mapping[str, Any]]] = {}

    # -- records
    def records(self, domain: str) -> List[Mapping[str, Any]]:
        if domain not in self._records:
            try:
                self._records[domain] = list(_fr._canonical_domain_records(self.context, domain))
            except Exception:
                self._records[domain] = list(self.context.pool.records_for_domain(domain))
        return self._records[domain]

    def record_name(self, record: Mapping[str, Any]) -> str:
        return str(_get(record, "name", "hotelname_en") or "").strip()

    def find_domain(self, domain: str, name: str) -> Optional[Mapping[str, Any]]:
        key = (domain, norm(name))
        if key not in self._by_name:
            found = None
            if key[1]:
                for record in self.records(domain):
                    if norm(self.record_name(record)) == key[1]:
                        found = record
                        break
                if found is None:
                    try:
                        found = _fr._find_named_record(self.context, domain, name)
                    except Exception:
                        found = None
            self._by_name[key] = found
        return self._by_name[key]

    def find(self, kind: str, name: str) -> Optional[Mapping[str, Any]]:
        record = self.find_domain(domain_for(kind), name)
        if record is None and kind == "breakfast":
            hotel = self.find_domain("hotel", name)
            if hotel is not None:
                return {"_hotel_breakfast": True, "name": self.record_name(hotel)}
        return record

    def record_for_activity(self, activity: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
        kind = kind_of(activity)
        if kind not in MEAL_TYPES and kind not in {"attraction", "accommodation"}:
            return None
        return self.find(kind, str(activity.get("position") or ""))

    # -- activity construction
    def make(self, record: Mapping[str, Any], kind: str) -> Dict[str, Any]:
        if record.get("_hotel_breakfast"):
            return {"type": "breakfast", "position": record["name"], "start_time": "07:30", "end_time": "08:15",
                    "price": 0.0, "cost": 0.0, "tickets": self.people, "transports": []}
        domain = domain_for(kind)
        activity = make_activity(record, domain, self.task, slot=kind if kind in MEAL_TYPES else None)
        activity["position"] = self.record_name(record) or activity.get("position")
        activity["transports"] = []
        if domain == "attraction":
            activity["tickets"] = self.people
        return activity

    def default_minutes(self, record: Mapping[str, Any], kind: str) -> int:
        if kind == "attraction":
            hours = _float(_get(record, "recommendmintime", "recommend_min_time"))
            if hours:
                return int(min(240, max(30, round(hours * 60))))
        return DEFAULT_MINUTES.get(kind, 60)

    def hours(self, record: Optional[Mapping[str, Any]]) -> Optional[Tuple[int, int]]:
        if not record or record.get("_hotel_breakfast"):
            return None
        opening = to_min(_get(record, "opentime", "open_time"))
        closing = to_min(_get(record, "endtime", "end_time", "close_time"))
        if opening is None or closing is None:
            return None
        if closing <= opening:
            closing += 24 * 60
        return opening, closing

    # -- prompt material
    def annotate(self, activity: Mapping[str, Any]) -> str:
        """Category and opening hours of a place in the plan."""
        record = self.record_for_activity(activity)
        if not record:
            return ""
        if record.get("_hotel_breakfast"):
            return "breakfast at the hotel"
        domain = domain_for(kind_of(activity))
        if domain == "hotel":
            feature = _get(record, "featurehoteltype", "feature") or ""
            beds = _get(record, "numbed", "room_type") or "?"
            return "{}; {} bed(s)/room".format(feature, beds)
        category = _get(record, "cuisine", "type") if domain == "restaurant" else _get(record, "type", "category")
        hours = self.hours(record)
        span = "open {}-{}".format(fmt(hours[0]), fmt(hours[1])) if hours else ""
        return "; ".join(part for part in (str(category or ""), span) if part)

    def describe(self, record: Mapping[str, Any], kind: str) -> str:
        domain = domain_for(kind)
        name = self.record_name(record)
        price = _float(_get(record, "price"), 0.0)
        if domain == "hotel":
            feature = _get(record, "featurehoteltype", "feature") or ""
            beds = _get(record, "numbed", "room_type") or "?"
            return '"{}" (hotel, {}, {} bed(s)/room, {:.0f}/room-night)'.format(name, feature, beds, price)
        hours = self.hours(record)
        span = "{}-{}".format(fmt(hours[0]), fmt(hours[1])) if hours else "hours n/a"
        if domain == "restaurant":
            cuisine = _get(record, "cuisine", "type") or ""
            return '"{}" (restaurant, {}, open {}, {:.0f}/person)'.format(name, cuisine, span, price)
        category = _get(record, "type", "category") or ""
        minutes = self.default_minutes(record, "attraction")
        return '"{}" (attraction, {}, open {}, {:.0f}/ticket, about {} min)'.format(name, category, span, price, minutes)

    def candidates(self, domain: str, exclude: set, text: str, limit: int) -> List[str]:
        """Pool candidates not in the plan; names that appear in the request come first."""
        request = norm(text)
        pool = list(self.context.pool.records_for_domain(domain)) if self.context.pool else []
        mentioned, others, seen = [], [], set()
        for record in pool + self.records(domain):
            name = self.record_name(record)
            key = norm(name)
            if not key or key in seen or key in exclude:
                continue
            seen.add(key)
            if len(key) >= 4 and key in request:
                mentioned.append(record)
            elif len(others) < limit and record in pool:
                others.append(record)
        chosen = mentioned + others
        return [self.describe(record, domain) for record in chosen[: limit + len(mentioned)]]

    # -- query operation
    def query(self, raw: Mapping[str, Any], limit: int = 8) -> List[str]:
        kind = str(raw.get("kind") or raw.get("type_of") or "attraction").casefold()
        domain = domain_for(kind)
        if domain not in {"attraction", "restaurant", "hotel"}:
            return []
        name = norm(raw.get("name"))
        category = norm(raw.get("category") or raw.get("cuisine") or raw.get("feature") or raw.get("type"))
        max_price = _float(raw.get("max_price"))
        open_at = to_min(raw.get("open_at"))
        near = self._location(raw.get("near"))
        rows = []
        for record in self.records(domain):
            record_name = norm(self.record_name(record))
            if name and name not in record_name:
                continue
            if category:
                values = norm(" ".join(str(_get(record, key) or "") for key in ("type", "cuisine", "featurehoteltype", "feature")))
                if category not in values:
                    continue
            price = _float(_get(record, "price"), 0.0)
            if max_price is not None and price > max_price:
                continue
            if open_at is not None and domain != "hotel":
                hours = self.hours(record)
                if hours and not hours[0] <= open_at < hours[1]:
                    continue
            distance = self._distance(near, record) if near else None
            rows.append((distance if distance is not None else price, distance, record))
        rows.sort(key=lambda row: row[0])
        result = []
        for _, distance, record in rows[:limit]:
            text = self.describe(record, domain)
            if distance is not None:
                text += " {:.1f} km away".format(distance)
            result.append(text)
        return result

    def _location(self, name: Any) -> Optional[Tuple[float, float]]:
        if not name:
            return None
        for domain in ("attraction", "restaurant", "hotel"):
            record = self.find_domain(domain, str(name))
            if record is not None:
                lat, lon = _float(_get(record, "lat")), _float(_get(record, "lon"))
                if lat is not None and lon is not None:
                    return lat, lon
        return None

    def _distance(self, origin: Tuple[float, float], record: Mapping[str, Any]) -> Optional[float]:
        lat, lon = _float(_get(record, "lat")), _float(_get(record, "lon"))
        if lat is None or lon is None:
            return None
        lat1, lon1, lat2, lon2 = map(math.radians, (origin[0], origin[1], lat, lon))
        a = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
        return 6371.0 * 2 * math.asin(math.sqrt(a))


__all__ = ["Catalog", "domain_for"]
