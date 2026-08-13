"""Intermediate representation objects for the TPC OR bridge.

The IR is intentionally plain dataclasses plus string-valued enums so it can be
serialized, tested, and imported without solver or environment dependencies.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from enum import Enum
from typing import Any, Dict, List, Optional


class ConstraintKind(str, Enum):
    UNKNOWN = "unknown"
    BUDGET_TOTAL = "budget_total"
    BUDGET_INTERCITY = "budget_intercity"
    BUDGET_HOTEL = "budget_hotel"
    BUDGET_RESTAURANT = "budget_restaurant"
    BUDGET_ATTRACTION = "budget_attraction"
    INNERCITY_BUDGET = "innercity_budget"
    HOTEL_FEATURE = "hotel_feature"
    HOTEL_NAME = "hotel_name"
    HOTEL_NEAR_POI = "hotel_near_poi"
    ROOM_TYPE = "room_type"
    ROOM_COUNT = "room_count"
    ATTRACTION_TYPE = "attraction_type"
    ATTRACTION_NAME = "attraction_name"
    RESTAURANT_CUISINE = "restaurant_cuisine"
    RESTAURANT_NAME = "restaurant_name"
    INNERCITY_MODE = "innercity_mode"
    INTERCITY_MODE = "intercity_mode"
    VISIT_ORDER = "visit_order"
    VISIT_TIME_WINDOW = "visit_time_window"
    IF_DISTANCE_GT_MODE = "if_distance_gt_mode"


class Operator(str, Enum):
    REQUIRE_ANY = "require_any"
    REQUIRE_ALL = "require_all"
    FORBID_ANY = "forbid_any"
    LEQ = "leq"
    EQ = "eq"
    PREFER = "prefer"
    UNKNOWN = "unknown"


ALL_CONSTRAINT_KINDS = tuple(kind.value for kind in ConstraintKind)
ALL_OPERATORS = tuple(operator.value for operator in Operator)

CONSTRAINT_UNKNOWN = ConstraintKind.UNKNOWN.value
BUDGET_TOTAL = ConstraintKind.BUDGET_TOTAL.value
BUDGET_INTERCITY = ConstraintKind.BUDGET_INTERCITY.value
BUDGET_HOTEL = ConstraintKind.BUDGET_HOTEL.value
BUDGET_RESTAURANT = ConstraintKind.BUDGET_RESTAURANT.value
BUDGET_ATTRACTION = ConstraintKind.BUDGET_ATTRACTION.value
INNERCITY_BUDGET = ConstraintKind.INNERCITY_BUDGET.value
HOTEL_FEATURE = ConstraintKind.HOTEL_FEATURE.value
HOTEL_NAME = ConstraintKind.HOTEL_NAME.value
HOTEL_NEAR_POI = ConstraintKind.HOTEL_NEAR_POI.value
ROOM_TYPE = ConstraintKind.ROOM_TYPE.value
ROOM_COUNT = ConstraintKind.ROOM_COUNT.value
ATTRACTION_TYPE = ConstraintKind.ATTRACTION_TYPE.value
ATTRACTION_NAME = ConstraintKind.ATTRACTION_NAME.value
RESTAURANT_CUISINE = ConstraintKind.RESTAURANT_CUISINE.value
RESTAURANT_NAME = ConstraintKind.RESTAURANT_NAME.value
INNERCITY_MODE = ConstraintKind.INNERCITY_MODE.value
INTERCITY_MODE = ConstraintKind.INTERCITY_MODE.value
VISIT_ORDER = ConstraintKind.VISIT_ORDER.value
VISIT_TIME_WINDOW = ConstraintKind.VISIT_TIME_WINDOW.value
IF_DISTANCE_GT_MODE = ConstraintKind.IF_DISTANCE_GT_MODE.value

REQUIRE_ANY = Operator.REQUIRE_ANY.value
REQUIRE_ALL = Operator.REQUIRE_ALL.value
FORBID_ANY = Operator.FORBID_ANY.value
LEQ = Operator.LEQ.value
EQ = Operator.EQ.value
PREFER = Operator.PREFER.value
UNKNOWN = Operator.UNKNOWN.value

CONSTRAINT_KINDS = ALL_CONSTRAINT_KINDS
OPERATORS = ALL_OPERATORS


@dataclass
class ConstraintIR:
    """A normalized hard or soft condition extracted from a task."""

    kind: str
    operator: str = Operator.UNKNOWN.value
    value: Any = None
    unit: Optional[str] = None
    scope: Optional[str] = None
    text: str = ""
    raw_text: str = ""
    source: str = "unknown"
    confidence: float = 0.0
    day: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.raw_text and self.text:
            self.raw_text = self.text
        try:
            self.confidence = max(0.0, min(1.0, float(self.confidence)))
        except (TypeError, ValueError):
            self.confidence = 0.0
        if not self.source:
            self.source = "unknown"

    def to_dict(self) -> Dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass
class OrGroupIR:
    """A group of constraints where satisfying any member can satisfy the group."""

    id: str
    constraints: List[ConstraintIR] = field(default_factory=list)
    operator: str = Operator.REQUIRE_ANY.value
    text: str = ""
    raw_text: str = ""
    source: str = "unknown"
    confidence: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.raw_text and self.text:
            self.raw_text = self.text
        try:
            self.confidence = max(0.0, min(1.0, float(self.confidence)))
        except (TypeError, ValueError):
            self.confidence = 0.0
        if not self.source:
            self.source = "unknown"

    def to_dict(self) -> Dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass
class TaskIR:
    """Top-level normalized task consumed by planners."""

    uid: str = ""
    days: int = 0
    people_number: int = 1
    start_city: str = ""
    target_city: str = ""
    nature_language: str = ""
    constraints: List[ConstraintIR] = field(default_factory=list)
    or_groups: List[OrGroupIR] = field(default_factory=list)
    raw_query: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass
class CandidatePool:
    """Candidate records available to a planner.

    Records are intentionally dictionaries so the bridge can ingest either raw
    environment rows or pre-normalized candidates without coupling this package
    to the environment database.
    """

    intercity_options: List[Dict[str, Any]] = field(default_factory=list)
    innercity_options: List[Dict[str, Any]] = field(default_factory=list)
    hotel_options: List[Dict[str, Any]] = field(default_factory=list)
    restaurant_options: List[Dict[str, Any]] = field(default_factory=list)
    attraction_options: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass
class PlanDraft:
    """A tentative itinerary before final schema rendering and validation."""

    itinerary: List[Dict[str, Any]] = field(default_factory=list)
    selected: Dict[str, Any] = field(default_factory=dict)
    cost_breakdown: Dict[str, float] = field(default_factory=dict)
    score: Optional[float] = None
    feasible: bool = True
    notes: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return _jsonable(asdict(self))


@dataclass
class RepairReport:
    """Result of checking or repairing a draft plan."""

    feasible: bool = True
    issues: List[str] = field(default_factory=list)
    changes: List[str] = field(default_factory=list)
    plan: Optional[PlanDraft] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return _jsonable(asdict(self))


def _jsonable(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value
