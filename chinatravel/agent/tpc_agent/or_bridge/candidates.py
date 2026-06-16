"""Candidate generation for the TPC OR bridge."""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from .ir import CandidatePool, ConstraintKind, Operator, TaskIR
from .utils import clean_text, normalize_token


logger = logging.getLogger(__name__)


@dataclass
class HotelCandidate:
    id: Any
    name: str
    city: str
    price: Optional[float] = None
    feature: str = ""
    room_type: str = ""
    lat: Optional[float] = None
    lon: Optional[float] = None
    distance_to_poi: Optional[float] = None
    tags: List[str] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> Dict[str, Any]:
        return _record(self)


@dataclass
class AttractionCandidate:
    id: Any
    name: str
    city: str
    type: str = ""
    price: Optional[float] = None
    open_time: str = ""
    end_time: str = ""
    recommend_min_time: Optional[float] = None
    recommend_max_time: Optional[float] = None
    lat: Optional[float] = None
    lon: Optional[float] = None
    tags: List[str] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> Dict[str, Any]:
        return _record(self)


@dataclass
class RestaurantCandidate:
    id: Any
    name: str
    city: str
    cuisine: str = ""
    price: Optional[float] = None
    open_time: str = ""
    end_time: str = ""
    meal_tags: List[str] = field(default_factory=list)
    lat: Optional[float] = None
    lon: Optional[float] = None
    tags: List[str] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> Dict[str, Any]:
        return _record(self)


@dataclass
class IntercityCandidate:
    id: Any
    start_city: str
    target_city: str
    mode: str
    direction: str
    from_station: str = ""
    to_station: str = ""
    begin_time: str = ""
    end_time: str = ""
    duration: Optional[float] = None
    cost: Optional[float] = None
    tags: List[str] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> Dict[str, Any]:
        return _record(self)


@dataclass
class TransportCandidate:
    city: str
    start: str
    end: str
    mode: str
    start_time: str = ""
    end_time: str = ""
    cost: Optional[float] = None
    distance: Optional[float] = None
    segments: List[Dict[str, Any]] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> Dict[str, Any]:
        return _record(self)


class CandidateGenerator:
    """Generate compact candidate pools from TaskIR and EnvAdapter."""

    def __init__(
        self,
        task_or_adapter: Any = None,
        adapter: Any = None,
        max_hotels: int = 30,
        max_attractions: int = 50,
        max_restaurants: int = 60,
        max_intercity_each_direction: int = 8,
    ):
        if isinstance(task_or_adapter, TaskIR):
            self.task = task_or_adapter
            self.adapter = adapter
        else:
            self.task = None
            self.adapter = adapter if adapter is not None else task_or_adapter
        self.max_hotels = max_hotels
        self.max_attractions = max_attractions
        self.max_restaurants = max_restaurants
        self.max_intercity_each_direction = max_intercity_each_direction

    def generate(self, task: Optional[TaskIR] = None, adapter: Any = None) -> CandidatePool:
        task = task or self.task
        self.adapter = adapter or self.adapter
        if task is None:
            raise ValueError("CandidateGenerator.generate requires a TaskIR")
        if self.adapter is None:
            raise ValueError("CandidateGenerator.generate requires an EnvAdapter")

        city = task.target_city
        hotels = self._hotel_candidates(task, city)
        attractions = self._attraction_candidates(task, city)
        restaurants = self._restaurant_candidates(task, city)
        intercity = self._intercity_candidates(task)

        return CandidatePool(
            intercity_options=[candidate.to_record() for candidate in intercity],
            innercity_options=[],
            hotel_options=[candidate.to_record() for candidate in hotels],
            restaurant_options=[candidate.to_record() for candidate in restaurants],
            attraction_options=[candidate.to_record() for candidate in attractions],
            metadata={
                "transport_generation": "lazy_via_env_adapter_goto",
                "max_hotels": self.max_hotels,
                "max_attractions": self.max_attractions,
                "max_restaurants": self.max_restaurants,
                "max_intercity_each_direction": self.max_intercity_each_direction,
            },
        )

    def _hotel_candidates(self, task: TaskIR, city: str) -> List[HotelCandidate]:
        df = self.adapter.accommodations(city)
        if df.empty:
            logger.warning("no accommodation candidates for %s", city)
            return []

        name_col = get_col(df, ("name", "hotelname_en", "hotelName", "hotel_name"))
        feature_col = get_col(df, ("featurehoteltype", "featureHotelType", "feature", "type"))
        room_col = get_col(df, ("numbed", "numBed", "room_type", "roomtype"))
        price_col = get_col(df, ("price", "cost", "Price"))
        lat_col = get_col(df, ("lat", "latitude"))
        lon_col = get_col(df, ("lon", "lng", "longitude"))

        if name_col is None:
            logger.warning("hotel name column missing; no hotel candidates generated")
            return []

        rows = _rows(df)
        selected: List[Tuple[Mapping[str, Any], List[str], Optional[float]]] = []

        required_names = _constraint_values(task, ConstraintKind.HOTEL_NAME.value, include_forbid=False)
        forbidden_names = _constraint_values(task, ConstraintKind.HOTEL_NAME.value, forbid_only=True)
        required_features = _constraint_values(
            task, ConstraintKind.HOTEL_FEATURE.value, include_forbid=False
        )
        forbidden_features = _constraint_values(
            task, ConstraintKind.HOTEL_FEATURE.value, forbid_only=True
        )
        required_rooms = _constraint_values(task, ConstraintKind.ROOM_TYPE.value, include_forbid=False)
        near_pois = _near_poi_constraints(task)
        mandatory_pois = _mandatory_poi_names(task)

        for row in rows:
            if _value_matches(row.get(name_col), forbidden_names):
                continue
            if feature_col and _value_matches(row.get(feature_col), forbidden_features):
                continue

            tags: List[str] = []
            distance = None
            if _value_matches(row.get(name_col), required_names):
                tags.append("mandatory_name")
            if feature_col and _value_matches(row.get(feature_col), required_features):
                tags.append("required_feature")
            if room_col and _room_type(row.get(room_col)) in {_room_type(value) for value in required_rooms}:
                tags.append("required_room_type")

            for poi, threshold in near_pois:
                candidate_distance = _distance_from_row_to_poi(
                    self.adapter,
                    city,
                    row,
                    poi,
                    lat_col,
                    lon_col,
                )
                if candidate_distance is not None and candidate_distance <= threshold:
                    tags.append("near_required_poi")
                    distance = candidate_distance if distance is None else min(distance, candidate_distance)

            for poi in mandatory_pois:
                candidate_distance = _distance_from_row_to_poi(
                    self.adapter,
                    city,
                    row,
                    poi,
                    lat_col,
                    lon_col,
                )
                if candidate_distance is not None and candidate_distance <= 5.0:
                    tags.append("near_mandatory_poi")
                    distance = candidate_distance if distance is None else min(distance, candidate_distance)

            if tags:
                selected.append((row, tags, distance))

        cheapest = sorted(rows, key=lambda row: _price(row, price_col))[: self.max_hotels]
        selected.extend((row, ["cheap"], None) for row in cheapest)

        candidates = [
            _hotel_candidate(row, city, name_col, feature_col, room_col, price_col, lat_col, lon_col, tags, distance)
            for row, tags, distance in selected
        ]
        return _compact_hotels(_dedupe_candidates(candidates), self.max_hotels)

    def _attraction_candidates(self, task: TaskIR, city: str) -> List[AttractionCandidate]:
        df = self.adapter.attractions(city)
        if df.empty:
            logger.warning("no attraction candidates for %s", city)
            return []

        name_col = get_col(df, ("name", "attraction_name", "position"))
        type_col = get_col(df, ("type", "attraction_type", "category"))
        price_col = get_col(df, ("price", "cost", "ticket"))
        open_col = get_col(df, ("opentime", "open_time", "start_time"))
        end_col = get_col(df, ("endtime", "close_time", "end_time"))
        lat_col = get_col(df, ("lat", "latitude"))
        lon_col = get_col(df, ("lon", "lng", "longitude"))
        min_col = get_col(df, ("recommendmintime", "recommend_min_time", "mintime"))
        max_col = get_col(df, ("recommendmaxtime", "recommend_max_time", "maxtime"))

        if name_col is None:
            logger.warning("attraction name column missing; no attraction candidates generated")
            return []

        required_names = _constraint_values(
            task, ConstraintKind.ATTRACTION_NAME.value, include_forbid=False
        )
        forbidden_names = _constraint_values(
            task, ConstraintKind.ATTRACTION_NAME.value, forbid_only=True
        )
        required_types = _constraint_values(
            task, ConstraintKind.ATTRACTION_TYPE.value, include_forbid=False
        )
        forbidden_types = _constraint_values(
            task, ConstraintKind.ATTRACTION_TYPE.value, forbid_only=True
        )
        windows = _visit_windows(task)

        selected = []
        for row in _rows(df):
            if _value_matches(row.get(name_col), forbidden_names):
                continue
            if type_col and _value_matches(row.get(type_col), forbidden_types):
                continue
            tags: List[str] = []
            if _value_matches(row.get(name_col), required_names):
                tags.append("mandatory_name")
            if type_col and _value_matches(row.get(type_col), required_types):
                tags.append("required_type")
            if _price(row, price_col) <= 0:
                tags.append("free")
            if _price(row, price_col) <= 50:
                tags.append("cheap")
            if _open_for_any_window(row, open_col, end_col, windows):
                tags.append("open_window_feasible")
            if tags:
                selected.append((row, tags))

        selected.extend(
            (row, ["cheap"])
            for row in sorted(_rows(df), key=lambda item: _price(item, price_col))[: self.max_attractions]
            if not _value_matches(row.get(name_col), forbidden_names)
            and not (type_col and _value_matches(row.get(type_col), forbidden_types))
        )

        candidates = [
            _attraction_candidate(
                row,
                city,
                name_col,
                type_col,
                price_col,
                open_col,
                end_col,
                min_col,
                max_col,
                lat_col,
                lon_col,
                tags,
            )
            for row, tags in selected
        ]
        return _compact_attractions(_dedupe_candidates(candidates), self.max_attractions)

    def _restaurant_candidates(self, task: TaskIR, city: str) -> List[RestaurantCandidate]:
        df = self.adapter.restaurants(city)
        if df.empty:
            logger.warning("no restaurant candidates for %s", city)
            return []

        name_col = get_col(df, ("name", "restaurant_name", "position"))
        cuisine_col = get_col(df, ("cuisine", "type", "restaurant_type"))
        price_col = get_col(df, ("price", "cost", "avg_price"))
        open_col = get_col(df, ("opentime", "open_time", "start_time"))
        end_col = get_col(df, ("endtime", "close_time", "end_time"))
        lat_col = get_col(df, ("lat", "latitude"))
        lon_col = get_col(df, ("lon", "lng", "longitude"))

        if name_col is None:
            logger.warning("restaurant name column missing; no restaurant candidates generated")
            return []

        required_names = _constraint_values(
            task, ConstraintKind.RESTAURANT_NAME.value, include_forbid=False
        )
        forbidden_names = _constraint_values(
            task, ConstraintKind.RESTAURANT_NAME.value, forbid_only=True
        )
        required_cuisines = _constraint_values(
            task, ConstraintKind.RESTAURANT_CUISINE.value, include_forbid=False
        )
        forbidden_cuisines = _constraint_values(
            task, ConstraintKind.RESTAURANT_CUISINE.value, forbid_only=True
        )

        selected = []
        for row in _rows(df):
            if _value_matches(row.get(name_col), forbidden_names):
                continue
            if cuisine_col and _value_matches(row.get(cuisine_col), forbidden_cuisines):
                continue
            meal_tags = _meal_tags(row, open_col, end_col)
            tags: List[str] = []
            if _value_matches(row.get(name_col), required_names):
                tags.append("mandatory_name")
            if cuisine_col and _value_matches(row.get(cuisine_col), required_cuisines):
                tags.append("required_cuisine")
            if meal_tags:
                tags.append("meal_window_feasible")
            if tags:
                selected.append((row, tags, meal_tags))

        selected.extend(
            (row, ["cheap"], _meal_tags(row, open_col, end_col))
            for row in sorted(_rows(df), key=lambda item: _price(item, price_col))[: self.max_restaurants]
            if not _value_matches(row.get(name_col), forbidden_names)
            and not (cuisine_col and _value_matches(row.get(cuisine_col), forbidden_cuisines))
        )

        candidates = [
            _restaurant_candidate(
                row,
                city,
                name_col,
                cuisine_col,
                price_col,
                open_col,
                end_col,
                lat_col,
                lon_col,
                tags,
                meal_tags,
            )
            for row, tags, meal_tags in selected
        ]
        return _compact_restaurants(_dedupe_candidates(candidates), self.max_restaurants)

    def _intercity_candidates(self, task: TaskIR) -> List[IntercityCandidate]:
        if not task.start_city or not task.target_city:
            return []

        budget = _first_budget(task, ConstraintKind.BUDGET_INTERCITY.value)
        forbidden = _forbidden_intercity(task)
        required = _required_intercity(task)
        candidates: List[IntercityCandidate] = []

        for direction, start, target in (
            ("outbound", task.start_city, task.target_city),
            ("return", task.target_city, task.start_city),
        ):
            modes = _allowed_intercity_modes(direction, forbidden, required)
            for mode in modes:
                df = self.adapter.intercity(start, target, mode)
                if df.empty:
                    logger.info("no intercity candidates for %s %s -> %s", mode, start, target)
                    continue
                selected_rows = _select_intercity_rows(
                    df,
                    budget,
                    self.max_intercity_each_direction,
                    prefer_latest=(direction == "return"),
                )
                candidates.extend(
                    _intercity_candidate(row, start, target, mode, direction)
                    for row in selected_rows
                )

        return _dedupe_candidates(candidates)


def build_candidate_pool(
    data: Optional[Mapping[str, Iterable[Dict[str, Any]]]] = None,
    task: Optional[TaskIR] = None,
) -> CandidatePool:
    """Backward-compatible pool builder for caller-supplied records."""

    data = data or {}
    kwargs: Dict[str, List[Dict[str, Any]]] = {}
    for canonical_key, aliases in _POOL_KEYS.items():
        records: Iterable[Dict[str, Any]] = []
        for alias in aliases:
            if alias in data:
                records = data[alias]
                break
        kwargs[canonical_key] = _normalize_records(records)

    pool = CandidatePool(**kwargs)
    if task is not None:
        return filter_pool_for_task(pool, task)
    return pool


def filter_pool_for_task(pool: CandidatePool, task: TaskIR) -> CandidatePool:
    return CandidatePool(
        intercity_options=_filter_intercity(pool.intercity_options, task),
        innercity_options=_filter_city(pool.innercity_options, task.target_city),
        hotel_options=_filter_city(pool.hotel_options, task.target_city),
        restaurant_options=_filter_city(pool.restaurant_options, task.target_city),
        attraction_options=_filter_city(pool.attraction_options, task.target_city),
        metadata=dict(pool.metadata),
    )


def cheapest(records: Iterable[Dict[str, Any]], cost_keys: Iterable[str]) -> Optional[Dict[str, Any]]:
    candidates = list(records)
    if not candidates:
        return None
    return min(candidates, key=lambda record: _record_cost(record, cost_keys))


def get_col(df: pd.DataFrame, candidates: Sequence[str]) -> Optional[str]:
    """Find a column by exact or normalized name; log and return None if absent."""

    if df is None or df.empty:
        return None
    columns = list(df.columns)
    for candidate in candidates:
        if candidate in columns:
            return candidate
    normalized = {_normalize_col(column): column for column in columns}
    for candidate in candidates:
        key = _normalize_col(candidate)
        if key in normalized:
            return normalized[key]
    logger.warning("missing column among %s; available=%s", list(candidates), columns)
    return None


def safe_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except TypeError:
        pass
    try:
        return float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return default


def safe_time(value: Any, default: str = "00:00") -> str:
    text = clean_text(value)
    if not text or text.casefold() in {"nan", "none", "不营业"}:
        return default
    if ":" not in text:
        return default
    parts = text.split(":")
    if len(parts) != 2:
        return default
    try:
        hour, minute = int(parts[0]), int(parts[1])
    except ValueError:
        return default
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return default
    return "{:02d}:{:02d}".format(hour, minute)


_POOL_KEYS = {
    "intercity_options": ("intercity_options", "intercity", "transportation", "trains", "flights"),
    "innercity_options": ("innercity_options", "innercity", "city_transportation"),
    "hotel_options": ("hotel_options", "hotels", "accommodation"),
    "restaurant_options": ("restaurant_options", "restaurants", "dining"),
    "attraction_options": ("attraction_options", "attractions", "pois"),
}


def _hotel_candidate(
    row: Mapping[str, Any],
    city: str,
    name_col: str,
    feature_col: Optional[str],
    room_col: Optional[str],
    price_col: Optional[str],
    lat_col: Optional[str],
    lon_col: Optional[str],
    tags: List[str],
    distance: Optional[float],
) -> HotelCandidate:
    return HotelCandidate(
        id=row.get("id", row.get(name_col)),
        name=clean_text(row.get(name_col)),
        city=city,
        price=_price(row, price_col),
        feature=clean_text(row.get(feature_col)) if feature_col else "",
        room_type=_room_type(row.get(room_col)) if room_col else "",
        lat=safe_float(row.get(lat_col)) if lat_col else None,
        lon=safe_float(row.get(lon_col)) if lon_col else None,
        distance_to_poi=distance,
        tags=_dedupe_strings(tags),
        raw=_jsonable_record(row),
    )


def _attraction_candidate(
    row: Mapping[str, Any],
    city: str,
    name_col: str,
    type_col: Optional[str],
    price_col: Optional[str],
    open_col: Optional[str],
    end_col: Optional[str],
    min_col: Optional[str],
    max_col: Optional[str],
    lat_col: Optional[str],
    lon_col: Optional[str],
    tags: List[str],
) -> AttractionCandidate:
    return AttractionCandidate(
        id=row.get("id", row.get(name_col)),
        name=clean_text(row.get(name_col)),
        city=city,
        type=clean_text(row.get(type_col)) if type_col else "",
        price=_price(row, price_col),
        open_time=safe_time(row.get(open_col), default=""),
        end_time=safe_time(row.get(end_col), default=""),
        recommend_min_time=safe_float(row.get(min_col)) if min_col else None,
        recommend_max_time=safe_float(row.get(max_col)) if max_col else None,
        lat=safe_float(row.get(lat_col)) if lat_col else None,
        lon=safe_float(row.get(lon_col)) if lon_col else None,
        tags=_dedupe_strings(tags),
        raw=_jsonable_record(row),
    )


def _restaurant_candidate(
    row: Mapping[str, Any],
    city: str,
    name_col: str,
    cuisine_col: Optional[str],
    price_col: Optional[str],
    open_col: Optional[str],
    end_col: Optional[str],
    lat_col: Optional[str],
    lon_col: Optional[str],
    tags: List[str],
    meal_tags: List[str],
) -> RestaurantCandidate:
    return RestaurantCandidate(
        id=row.get("id", row.get(name_col)),
        name=clean_text(row.get(name_col)),
        city=city,
        cuisine=clean_text(row.get(cuisine_col)) if cuisine_col else "",
        price=_price(row, price_col),
        open_time=safe_time(row.get(open_col), default=""),
        end_time=safe_time(row.get(end_col), default=""),
        meal_tags=_dedupe_strings(meal_tags),
        lat=safe_float(row.get(lat_col)) if lat_col else None,
        lon=safe_float(row.get(lon_col)) if lon_col else None,
        tags=_dedupe_strings(tags),
        raw=_jsonable_record(row),
    )


def _intercity_candidate(
    row: Mapping[str, Any],
    start_city: str,
    target_city: str,
    mode: str,
    direction: str,
) -> IntercityCandidate:
    id_col = "TrainID" if mode == "train" else "FlightID"
    return IntercityCandidate(
        id=row.get(id_col, row.get("id")),
        start_city=start_city,
        target_city=target_city,
        mode=mode,
        direction=direction,
        from_station=clean_text(row.get("From")),
        to_station=clean_text(row.get("To")),
        begin_time=safe_time(row.get("BeginTime"), default=""),
        end_time=safe_time(row.get("EndTime"), default=""),
        duration=safe_float(row.get("Duration")),
        cost=safe_float(row.get("Cost")),
        tags=_dedupe_strings(list(row.get("_candidate_tags", []))),
        raw=_jsonable_record(row),
    )


def _select_intercity_rows(
    df: pd.DataFrame,
    budget: Optional[float],
    max_count: int,
    prefer_latest: bool,
) -> List[Dict[str, Any]]:
    cost_col = get_col(df, ("Cost", "cost", "price"))
    duration_col = get_col(df, ("Duration", "duration"))
    begin_col = get_col(df, ("BeginTime", "begin_time", "start_time"))
    rows = _rows(df)
    selected: List[Dict[str, Any]] = []

    def add(rows_to_add: Iterable[Mapping[str, Any]], tag: str) -> None:
        for row in rows_to_add:
            item = dict(row)
            tags = list(item.get("_candidate_tags", []))
            tags.append(tag)
            item["_candidate_tags"] = _dedupe_strings(tags)
            selected.append(item)

    if cost_col:
        add(sorted(rows, key=lambda row: _price(row, cost_col))[:max_count], "cheapest")
    if duration_col:
        add(sorted(rows, key=lambda row: safe_float(row.get(duration_col), math.inf) or math.inf)[:max_count], "fastest")
    if begin_col:
        add(sorted(rows, key=lambda row: _time_minutes(row.get(begin_col)), reverse=prefer_latest)[:max_count], "latest_return" if prefer_latest else "earliest_outbound")
    if budget is not None and cost_col:
        add([row for row in rows if _price(row, cost_col) <= budget][:max_count], "budget_compatible")

    if not selected:
        selected = rows[:max_count]
    return _dedupe_records(selected)[:max_count]


def _constraint_values(
    task: TaskIR,
    kind: str,
    include_forbid: bool = True,
    forbid_only: bool = False,
) -> List[Any]:
    values: List[Any] = []
    for constraint in task.constraints:
        if constraint.kind != kind:
            continue
        is_forbid = constraint.operator == Operator.FORBID_ANY.value
        if forbid_only and not is_forbid:
            continue
        if not include_forbid and is_forbid:
            continue
        values.extend(_flatten_value(constraint.value))
    return values


def _flatten_value(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, set):
        return list(value)
    if isinstance(value, dict):
        return [value]
    return [value]


def _near_poi_constraints(task: TaskIR) -> List[Tuple[str, float]]:
    constraints = []
    for constraint in task.constraints:
        if constraint.kind != ConstraintKind.HOTEL_NEAR_POI.value:
            continue
        if not isinstance(constraint.value, dict):
            continue
        poi = clean_text(constraint.value.get("poi"))
        distance = safe_float(constraint.value.get("distance"))
        if poi and distance is not None:
            constraints.append((poi, distance))
    return constraints


def _mandatory_poi_names(task: TaskIR) -> List[str]:
    values = []
    for kind in (
        ConstraintKind.ATTRACTION_NAME.value,
        ConstraintKind.RESTAURANT_NAME.value,
    ):
        values.extend(_constraint_values(task, kind, include_forbid=False))
    for window in _visit_windows(task):
        if window.get("poi"):
            values.append(window["poi"])
    return [clean_text(value) for value in values if isinstance(value, str) and clean_text(value)]


def _visit_windows(task: TaskIR) -> List[Dict[str, Any]]:
    windows = []
    for constraint in task.constraints:
        if constraint.kind == ConstraintKind.VISIT_TIME_WINDOW.value and isinstance(constraint.value, dict):
            windows.append(constraint.value)
    return windows


def _first_budget(task: TaskIR, kind: str) -> Optional[float]:
    for constraint in task.constraints:
        if constraint.kind == kind and constraint.operator == Operator.LEQ.value:
            value = safe_float(constraint.value)
            if value is not None:
                return value
    return None


def _forbidden_intercity(task: TaskIR) -> Dict[str, set]:
    result = {"outbound": set(), "return": set(), "any": set()}
    constraints = [
        constraint
        for constraint in task.constraints
        if constraint.kind == ConstraintKind.INTERCITY_MODE.value and constraint.operator == Operator.FORBID_ANY.value
    ]
    has_directional = any(_is_directional_intercity_constraint(constraint) for constraint in constraints)
    for constraint in constraints:
        if constraint.kind != ConstraintKind.INTERCITY_MODE.value:
            continue
        if constraint.operator != Operator.FORBID_ANY.value:
            continue
        for value in _flatten_value(constraint.value):
            if isinstance(value, dict):
                for scope in ("outbound", "return"):
                    if scope in value:
                        result[scope].add(_intercity_mode(value[scope]))
            else:
                if has_directional and _is_llm_intercity_duplicate(constraint):
                    continue
                result["any"].add(_intercity_mode(value))
    return result


def _required_intercity(task: TaskIR) -> Dict[str, set]:
    result = {"outbound": set(), "return": set(), "any": set()}
    for constraint in task.constraints:
        if constraint.kind != ConstraintKind.INTERCITY_MODE.value:
            continue
        if constraint.operator == Operator.FORBID_ANY.value:
            continue
        for value in _flatten_value(constraint.value):
            if isinstance(value, dict):
                for scope in ("outbound", "return"):
                    if scope in value:
                        result[scope].add(_intercity_mode(value[scope]))
            else:
                result["any"].add(_intercity_mode(value))
    return result


def _allowed_intercity_modes(direction: str, forbidden: Dict[str, set], required: Dict[str, set]) -> List[str]:
    modes = {"train", "airplane"}
    if required[direction]:
        modes = set(required[direction])
    elif required["any"]:
        modes = set(required["any"])
    modes -= forbidden["any"]
    modes -= forbidden[direction]
    return sorted(modes)


def _is_directional_intercity_constraint(constraint: ConstraintIR) -> bool:
    value = constraint.value
    if isinstance(value, dict) and any(scope in value for scope in ("outbound", "return")):
        return True
    scope = str(getattr(constraint, "scope", "") or "").casefold()
    return scope in {"outbound", "return"}


def _is_llm_intercity_duplicate(constraint: ConstraintIR) -> bool:
    metadata = getattr(constraint, "metadata", {}) or {}
    if metadata.get("source_detail") == "nature_language_llm":
        return True
    if metadata.get("llm_raw"):
        return True
    source = str(getattr(constraint, "source", "") or "").casefold()
    return "llm" in source


def _intercity_mode(value: Any) -> str:
    token = clean_text(value).casefold()
    if token in {"flight", "plane", "air", "airplane", "fly"}:
        return "airplane"
    return "train" if token == "rail" else token


def _distance_from_row_to_poi(
    adapter: Any,
    city: str,
    row: Mapping[str, Any],
    poi: str,
    lat_col: Optional[str],
    lon_col: Optional[str],
) -> Optional[float]:
    poi_location = adapter.poi_location(city, poi)
    lat = safe_float(row.get(lat_col)) if lat_col else None
    lon = safe_float(row.get(lon_col)) if lon_col else None
    if poi_location is None or lat is None or lon is None:
        return None
    try:
        from chinatravel.environment.distance import geodesic

        return float(geodesic((lat, lon), poi_location).kilometers)
    except Exception as exc:
        logger.warning("distance calculation failed for %s: %s", poi, exc)
        return None


def _open_for_any_window(
    row: Mapping[str, Any],
    open_col: Optional[str],
    end_col: Optional[str],
    windows: List[Dict[str, Any]],
) -> bool:
    if not windows:
        return False
    open_time = safe_time(row.get(open_col), default="") if open_col else ""
    end_time = safe_time(row.get(end_col), default="") if end_col else ""
    if not open_time or not end_time:
        return False
    for window in windows:
        for time_value in _window_times(window):
            if _time_in_window(time_value, open_time, end_time):
                return True
    return False


def _window_times(window: Dict[str, Any]) -> List[str]:
    result = []
    for key in ("start", "end"):
        if key in window:
            result.append(safe_time(window[key], default=""))
    for event in ("arrive", "leave"):
        value = window.get(event)
        if isinstance(value, dict) and value.get("time"):
            result.append(safe_time(value.get("time"), default=""))
    return [time for time in result if time]


def _meal_tags(row: Mapping[str, Any], open_col: Optional[str], end_col: Optional[str]) -> List[str]:
    open_time = safe_time(row.get(open_col), default="") if open_col else ""
    end_time = safe_time(row.get(end_col), default="") if end_col else ""
    if not open_time or not end_time:
        return []
    meals = {"breakfast": "08:00", "lunch": "12:00", "dinner": "18:00"}
    return [meal for meal, time in meals.items() if _time_in_window(time, open_time, end_time)]


def _time_in_window(time_value: str, open_time: str, end_time: str) -> bool:
    value = _time_minutes(time_value)
    start = _time_minutes(open_time)
    end = _time_minutes(end_time)
    if start <= end:
        return start <= value <= end
    return value >= start or value <= end


def _time_minutes(value: Any) -> int:
    text = safe_time(value)
    hour, minute = text.split(":")
    return int(hour) * 60 + int(minute)


def _compact_hotels(candidates: List[HotelCandidate], max_count: int) -> List[HotelCandidate]:
    return _compact_by_group(
        candidates,
        max_count,
        lambda item: (
            normalize_token(item.feature),
            normalize_token(item.room_type),
            _price_bucket(item.price),
            _coord_bucket(item.lat, item.lon),
        ),
        lambda item: (0 if _has_priority_tag(item.tags) else 1, item.price if item.price is not None else math.inf),
    )


def _compact_attractions(candidates: List[AttractionCandidate], max_count: int) -> List[AttractionCandidate]:
    return _compact_by_group(
        candidates,
        max_count,
        lambda item: (
            normalize_token(item.type),
            _price_bucket(item.price),
            _open_bucket(item.open_time, item.end_time),
        ),
        lambda item: (0 if _has_priority_tag(item.tags) else 1, item.price if item.price is not None else math.inf),
    )


def _compact_restaurants(candidates: List[RestaurantCandidate], max_count: int) -> List[RestaurantCandidate]:
    return _compact_by_group(
        candidates,
        max_count,
        lambda item: (
            normalize_token(item.cuisine),
            _price_bucket(item.price),
            tuple(sorted(item.meal_tags)),
        ),
        lambda item: (0 if _has_priority_tag(item.tags) else 1, item.price if item.price is not None else math.inf),
    )


def _compact_by_group(candidates: List[Any], max_count: int, group_key: Any, sort_key: Any) -> List[Any]:
    sorted_candidates = sorted(candidates, key=sort_key)
    by_group: Dict[Any, Any] = {}
    for candidate in sorted_candidates:
        key = group_key(candidate)
        if key not in by_group:
            by_group[key] = candidate
    compacted = list(by_group.values())
    if len(compacted) < max_count:
        seen = {_candidate_key(candidate) for candidate in compacted}
        for candidate in sorted_candidates:
            key = _candidate_key(candidate)
            if key not in seen:
                compacted.append(candidate)
                seen.add(key)
            if len(compacted) >= max_count:
                break
    return compacted[:max_count]


def _has_priority_tag(tags: List[str]) -> bool:
    return any(tag.startswith("mandatory") or tag.startswith("required") or tag == "near_required_poi" for tag in tags)


def _price_bucket(value: Optional[float]) -> str:
    if value is None:
        return "unknown"
    if value <= 0:
        return "free"
    if value < 100:
        return "0-100"
    if value < 300:
        return "100-300"
    if value < 800:
        return "300-800"
    return "800+"


def _coord_bucket(lat: Optional[float], lon: Optional[float]) -> Tuple[Optional[float], Optional[float]]:
    if lat is None or lon is None:
        return (None, None)
    return (round(lat, 1), round(lon, 1))


def _open_bucket(open_time: str, end_time: str) -> str:
    if not open_time or not end_time:
        return "unknown"
    return "{}-{}".format(open_time[:2], end_time[:2])


def _room_type(value: Any) -> str:
    text = clean_text(value).casefold()
    if text in {"1", "1.0", "single", "single bed", "single room"}:
        return "single"
    if text in {"2", "2.0", "twin", "twin bed", "twin room"}:
        return "twin"
    if text in {"3", "3.0", "family", "family room"}:
        return "family"
    return text


def _price(row: Mapping[str, Any], price_col: Optional[str]) -> float:
    if not price_col:
        return math.inf
    value = safe_float(row.get(price_col), math.inf)
    return value if value is not None else math.inf


def _rows(df: pd.DataFrame) -> List[Dict[str, Any]]:
    return [dict(row) for row in df.to_dict("records")]


def _normalize_records(records: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [dict(record) for record in records or []]


def _filter_city(records: Iterable[Dict[str, Any]], city: str) -> List[Dict[str, Any]]:
    city_token = normalize_token(city)
    if not city_token:
        return list(records)
    filtered = []
    for record in records:
        record_city = normalize_token(
            record.get("city")
            or record.get("target_city")
            or record.get("destination_city")
            or record.get("City")
        )
        if not record_city or record_city == city_token:
            filtered.append(record)
    return filtered


def _filter_intercity(records: Iterable[Dict[str, Any]], task: TaskIR) -> List[Dict[str, Any]]:
    start_token = normalize_token(task.start_city)
    target_token = normalize_token(task.target_city)
    filtered = []
    for record in records:
        origin = normalize_token(record.get("start_city") or record.get("origin") or record.get("from"))
        destination = normalize_token(
            record.get("target_city") or record.get("destination") or record.get("to")
        )
        origin_ok = not origin or not start_token or origin == start_token
        destination_ok = not destination or not target_token or destination == target_token
        if origin_ok and destination_ok:
            filtered.append(record)
    return filtered


def _record_cost(record: Dict[str, Any], cost_keys: Iterable[str]) -> float:
    for key in cost_keys:
        value = record.get(key)
        if value is not None:
            parsed = safe_float(value)
            if parsed is not None:
                return parsed
    return 0.0


def _value_matches(value: Any, targets: Sequence[Any]) -> bool:
    text = normalize_token(value)
    if not text:
        return False
    for target in targets:
        if isinstance(target, dict):
            continue
        target_text = normalize_token(target)
        if target_text and (text == target_text or target_text in text or text in target_text):
            return True
    return False


def _normalize_col(value: Any) -> str:
    return "".join(ch for ch in str(value).casefold() if ch.isalnum())


def _record(candidate: Any) -> Dict[str, Any]:
    return _jsonable_record(asdict(candidate))


def _jsonable_record(record: Mapping[str, Any]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in dict(record).items():
        result[str(key)] = _jsonable_value(value)
    return result


def _jsonable_value(value: Any) -> Any:
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return _jsonable_record(value)
    if isinstance(value, list):
        return [_jsonable_value(item) for item in value]
    return value


def _dedupe_candidates(candidates: Iterable[Any]) -> List[Any]:
    seen = set()
    result = []
    for candidate in candidates:
        key = _candidate_key(candidate)
        if key not in seen:
            seen.add(key)
            result.append(candidate)
    return result


def _candidate_key(candidate: Any) -> Tuple[Any, ...]:
    if isinstance(candidate, IntercityCandidate):
        return (candidate.direction, candidate.mode, candidate.id, candidate.begin_time)
    return (getattr(candidate, "city", ""), getattr(candidate, "name", ""), getattr(candidate, "id", None))


def _dedupe_records(records: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    result = []
    for record in records:
        key = (
            record.get("TrainID") or record.get("FlightID") or record.get("id"),
            record.get("mode"),
            record.get("BeginTime"),
            tuple(record.get("_candidate_tags", [])),
        )
        if key not in seen:
            seen.add(key)
            result.append(dict(record))
    return result


def _dedupe_strings(values: Iterable[str]) -> List[str]:
    seen = set()
    result = []
    for value in values:
        text = clean_text(value)
        key = text.casefold()
        if key and key not in seen:
            seen.add(key)
            result.append(text)
    return result
