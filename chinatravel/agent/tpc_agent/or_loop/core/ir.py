"""Core intermediate representation for the TPCAgent V2 OR loop.

This module must stay lightweight. Importing it must not import ChinaTravel
environment tools, official evaluator wrappers, solver packages, or LLM clients.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Iterable, List, Mapping, Optional

from . import serialization


class IssueCategory(str, Enum):
    SCHEMA = "schema"
    COMMONSENSE = "commonsense"
    HARD_LOGIC = "hard_logic"
    TRANSPORT = "transport"
    TIME_WINDOW = "time_window"
    BUDGET = "budget"
    ENTITY = "entity"
    CANDIDATE = "candidate"
    SOLVER = "solver"
    ENVIRONMENT = "environment"
    LLM = "llm"
    UNKNOWN = "unknown"


class ToolName(str, Enum):
    EXPAND_CANDIDATES = "expand_candidates"
    REPLACE_ENTITY = "replace_entity"
    ADD_ACTIVITY = "add_activity"
    REMOVE_ACTIVITY = "remove_activity"
    ADD_REMOVE_ACTIVITY = "add_remove_activity"
    TRANSPORT_REPAIR = "transport_repair"
    TIME_WINDOW_REPAIR = "time_window_repair"
    BUDGET_REPAIR = "budget_repair"
    QUALITY_ENRICHMENT = "quality_enrichment"
    LOCAL_SEARCH = "local_search"
    MILP_OPTIMIZE = "milp_optimize"
    MILP = "milp"
    FINAL_REPAIR = "final_repair"
    NONE = "none"


class ActionName(str, Enum):
    EXPAND_CANDIDATES = "expand_candidates"
    REPLACE_CLOSED_ATTRACTION = "replace_closed_attraction"
    REMOVE_DUPLICATE_ATTRACTION = "remove_duplicate_attraction"
    REPAIR_TRANSPORT_CHAIN = "repair_transport_chain"
    FORCE_REQUIRED_ATTRACTION = "force_required_attraction"
    FORCE_REQUIRED_RESTAURANT = "force_required_restaurant"
    REMOVE_FORBIDDEN_ATTRACTION = "remove_forbidden_attraction"
    REMOVE_FORBIDDEN_RESTAURANT = "remove_forbidden_restaurant"
    REMOVE_FORBIDDEN_HOTEL = "remove_forbidden_hotel"
    REPLACE_HOTEL_FOR_REQUIREMENT = "replace_hotel_for_requirement"
    ENFORCE_TIME_WINDOW = "enforce_time_window"
    FIX_INNERCITY_MODE = "fix_innercity_mode"
    FIX_INTERCITY_MODE_OR_BUDGET = "fix_intercity_mode_or_budget"
    REDUCE_TOTAL_BUDGET = "reduce_total_budget"
    REDUCE_INNERCITY_BUDGET = "reduce_innercity_budget"
    USE_LOCAL_SEARCH_FOR_POINT_REPAIR = "use_local_search_for_point_repair"
    USE_MILP_FOR_GLOBAL_RESELECTION = "use_milp_for_global_reselection"
    IMPROVE_DAV_DDR = "improve_dav_ddr"
    NO_CHANGE = "no_change"
    UNCERTAIN = "uncertain"
    NOOP = "noop"
    REPLACE_ENTITY = "replace_entity"
    ADD_ACTIVITY = "add_activity"
    REMOVE_ACTIVITY = "remove_activity"
    REPAIR_TRANSPORT = "repair_transport"
    REDUCE_BUDGET = "reduce_budget"
    OPTIMIZE_MILP = "optimize_milp"
    FINAL_REPAIR = "final_repair"


class ScoreDimension(str, Enum):
    SCHEMA_OK = "schema_ok"
    COMMONSENSE_OK = "commonsense_ok"
    HARD_LOGIC_OK = "hard_logic_ok"
    HARD_FAILURE_COUNT = "hard_failure_count"
    CRITICAL_ISSUE_COUNT = "critical_issue_count"
    BUDGET_EXCESS = "budget_excess"
    DAV_CAPPED = "dav_capped"
    DDR_CAPPED = "ddr_capped"
    ATT = "att"
    TOTAL_COST = "total_cost"
    FAILURE_COUNT = "failure_count"
    COST = "cost"
    BUDGET_SLACK = "budget_slack"
    ACTIVITY_VOLUME = "activity_volume"
    DIVERSITY = "diversity"


ISSUE_CATEGORIES = tuple(item.value for item in IssueCategory)
TOOL_NAMES = tuple(item.value for item in ToolName)
ACTION_NAMES = tuple(item.value for item in ActionName)
SCORE_DIMENSIONS = tuple(item.value for item in ScoreDimension)


class DictMixin:
    def to_dict(self) -> Dict[str, Any]:
        return serialization.to_dict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Any:
        return serialization.from_dict(cls, data)


@dataclass
class ConstraintIR(DictMixin):
    kind: str = "unknown"
    operator: str = "unknown"
    value: Any = None
    unit: Optional[str] = None
    scope: Optional[str] = None
    text: str = ""
    raw_text: str = ""
    source: str = "unknown"
    confidence: float = 0.0
    day: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class OrGroupIR(DictMixin):
    id: str = ""
    constraints: List[ConstraintIR] = field(default_factory=list)
    operator: str = "require_any"
    text: str = ""
    raw_text: str = ""
    source: str = "unknown"
    confidence: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskIR(DictMixin):
    uid: str = ""
    days: int = 1
    people_number: int = 1
    start_city: str = ""
    target_city: str = ""
    nature_language: str = ""
    constraints: List[ConstraintIR] = field(default_factory=list)
    or_groups: List[OrGroupIR] = field(default_factory=list)
    raw_query: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CandidatePool(DictMixin):
    hotels: List[Dict[str, Any]] = field(default_factory=list)
    attractions: List[Dict[str, Any]] = field(default_factory=list)
    restaurants: List[Dict[str, Any]] = field(default_factory=list)
    intercity: List[Dict[str, Any]] = field(default_factory=list)
    innercity: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def hotel_options(self) -> List[Dict[str, Any]]:
        return self.hotels

    @hotel_options.setter
    def hotel_options(self, value: Iterable[Mapping[str, Any]]) -> None:
        self.hotels = _records(value)

    @property
    def attraction_options(self) -> List[Dict[str, Any]]:
        return self.attractions

    @attraction_options.setter
    def attraction_options(self, value: Iterable[Mapping[str, Any]]) -> None:
        self.attractions = _records(value)

    @property
    def restaurant_options(self) -> List[Dict[str, Any]]:
        return self.restaurants

    @restaurant_options.setter
    def restaurant_options(self, value: Iterable[Mapping[str, Any]]) -> None:
        self.restaurants = _records(value)

    @property
    def intercity_options(self) -> List[Dict[str, Any]]:
        return self.intercity

    @intercity_options.setter
    def intercity_options(self, value: Iterable[Mapping[str, Any]]) -> None:
        self.intercity = _records(value)

    @property
    def innercity_options(self) -> List[Dict[str, Any]]:
        return self.innercity

    @innercity_options.setter
    def innercity_options(self, value: Iterable[Mapping[str, Any]]) -> None:
        self.innercity = _records(value)

    def counts(self) -> Dict[str, int]:
        return {
            "hotel": len(self.hotels),
            "attraction": len(self.attractions),
            "restaurant": len(self.restaurants),
            "intercity": len(self.intercity),
            "innercity": len(self.innercity),
        }

    def merge(self, other: Any) -> "CandidatePool":
        other_pool = CandidatePool.from_any(other)
        return CandidatePool(
            hotels=self.hotels + other_pool.hotels,
            attractions=self.attractions + other_pool.attractions,
            restaurants=self.restaurants + other_pool.restaurants,
            intercity=self.intercity + other_pool.intercity,
            innercity=self.innercity + other_pool.innercity,
            metadata={**self.metadata, **other_pool.metadata},
        ).dedupe()

    def filtered(self, domain: str, filters: Optional[Mapping[str, Any]] = None) -> List[Dict[str, Any]]:
        filters = dict(filters or {})
        records = list(self.records_for_domain(domain))
        result = []
        for record in records:
            if _record_matches(record, filters):
                result.append(dict(record))
        return result

    def dedupe(self) -> "CandidatePool":
        self.hotels = _dedupe(self.hotels)
        self.attractions = _dedupe(self.attractions)
        self.restaurants = _dedupe(self.restaurants)
        self.intercity = _dedupe(self.intercity)
        self.innercity = _dedupe(self.innercity)
        return self

    def records_for_domain(self, domain: str) -> List[Dict[str, Any]]:
        key = _domain_key(domain)
        return {
            "hotel": self.hotels,
            "attraction": self.attractions,
            "restaurant": self.restaurants,
            "intercity": self.intercity,
            "innercity": self.innercity,
        }.get(key, [])

    def set_domain(self, domain: str, records: Iterable[Mapping[str, Any]]) -> None:
        key = _domain_key(domain)
        if key == "hotel":
            self.hotels = _records(records)
        elif key == "attraction":
            self.attractions = _records(records)
        elif key == "restaurant":
            self.restaurants = _records(records)
        elif key == "intercity":
            self.intercity = _records(records)
        elif key == "innercity":
            self.innercity = _records(records)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hotels": serialization.to_dict(self.hotels),
            "attractions": serialization.to_dict(self.attractions),
            "restaurants": serialization.to_dict(self.restaurants),
            "intercity": serialization.to_dict(self.intercity),
            "innercity": serialization.to_dict(self.innercity),
            "metadata": serialization.to_dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CandidatePool":
        data = dict(data or {})
        return cls(
            hotels=_records(data.get("hotels", data.get("hotel_options", []))),
            attractions=_records(data.get("attractions", data.get("attraction_options", []))),
            restaurants=_records(data.get("restaurants", data.get("restaurant_options", []))),
            intercity=_records(data.get("intercity", data.get("intercity_options", []))),
            innercity=_records(data.get("innercity", data.get("innercity_options", []))),
            metadata=dict(data.get("metadata") or {}),
        )

    @classmethod
    def from_any(cls, value: Any) -> "CandidatePool":
        if isinstance(value, CandidatePool):
            return value
        if isinstance(value, Mapping):
            return cls.from_dict(dict(value))
        if hasattr(value, "to_dict"):
            return cls.from_dict(value.to_dict())
        return cls(metadata={"unsupported_pool_type": type(value).__name__})


@dataclass
class Issue(DictMixin):
    category: str = IssueCategory.UNKNOWN.value
    code: str = "unknown"
    message: str = ""
    severity: int = 3
    source: str = ""
    entity_type: Optional[str] = None
    entity_name: Optional[str] = None
    day: Optional[int] = None
    suggested_actions: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class FailureVector(DictMixin):
    schema_failures: int = 0
    commonsense_failures: int = 0
    hard_logic_failures: int = 0
    invalid_transport_edges: int = 0
    missing_transport_routes: int = 0
    closed_attractions: int = 0
    repeated_attractions: int = 0
    chronological_violations: int = 0
    meal_time_violations: int = 0
    intercity_fidelity_failures: int = 0
    accommodation_failures: int = 0
    wrong_cost_count: int = 0
    missing_required_attractions: int = 0
    missing_required_restaurants: int = 0
    missing_required_hotels: int = 0
    forbidden_attractions_used: int = 0
    forbidden_restaurants_used: int = 0
    forbidden_hotels_used: int = 0
    attraction_type_failures: int = 0
    restaurant_type_failures: int = 0
    hotel_feature_failures: int = 0
    time_window_failures: int = 0
    innercity_mode_failures: int = 0
    intercity_mode_failures: int = 0
    total_budget_excess: float = 0.0
    intercity_budget_excess: float = 0.0
    innercity_budget_excess: float = 0.0
    hotel_budget_excess: float = 0.0
    restaurant_budget_excess: float = 0.0
    attraction_budget_excess: float = 0.0
    candidate_missing_count: int = 0
    total_cost: float = 0.0
    issues: List[Issue] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def transport_failures(self) -> int:
        return self.invalid_transport_edges + self.missing_transport_routes

    @property
    def budget_failures(self) -> int:
        return int(
            self.total_budget_excess > 0
            or self.intercity_budget_excess > 0
            or self.innercity_budget_excess > 0
            or self.hotel_budget_excess > 0
            or self.restaurant_budget_excess > 0
            or self.attraction_budget_excess > 0
        )

    @property
    def entity_failures(self) -> int:
        return (
            self.missing_required_attractions
            + self.missing_required_restaurants
            + self.missing_required_hotels
            + self.forbidden_attractions_used
            + self.forbidden_restaurants_used
            + self.forbidden_hotels_used
        )

    @property
    def solver_failures(self) -> int:
        return int(self.metadata.get("solver_failures") or 0)

    @property
    def llm_failures(self) -> int:
        return int(self.metadata.get("llm_failures") or 0)

    def hard_failure_count(self) -> int:
        return int(
            self.schema_failures
            + self.commonsense_failures
            + self.hard_logic_failures
            + self.invalid_transport_edges
            + self.missing_transport_routes
            + self.closed_attractions
            + self.repeated_attractions
            + self.chronological_violations
            + self.meal_time_violations
            + self.intercity_fidelity_failures
            + self.accommodation_failures
            + self.wrong_cost_count
            + self.budget_failures
        )

    def total_failures(self) -> int:
        return int(
            self.hard_failure_count()
            + self.missing_required_attractions
            + self.missing_required_restaurants
            + self.missing_required_hotels
            + self.forbidden_attractions_used
            + self.forbidden_restaurants_used
            + self.forbidden_hotels_used
            + self.attraction_type_failures
            + self.restaurant_type_failures
            + self.hotel_feature_failures
            + self.time_window_failures
            + self.innercity_mode_failures
            + self.intercity_mode_failures
            + self.candidate_missing_count
        )


@dataclass
class ScoreReport(DictMixin):
    dimensions: Dict[str, float] = field(default_factory=dict)
    score_tuple: List[Any] = field(default_factory=list)
    evaluation: Dict[str, Any] = field(default_factory=dict)
    failure_vector: Optional[FailureVector] = None
    issues: List[Issue] = field(default_factory=list)
    dav: float = 0.0
    ddr: float = 0.0
    att: float = 0.0
    total_cost: float = 0.0
    official_available: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CandidatePlan(DictMixin):
    label: str
    plan: Dict[str, Any] = field(default_factory=dict)
    source: str = ""
    score: Optional[ScoreReport] = None
    evaluation: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def plan_json(self) -> Dict[str, Any]:
        return self.plan

    @plan_json.setter
    def plan_json(self, value: Mapping[str, Any]) -> None:
        self.plan = dict(value or {})


@dataclass
class RepairIntent(DictMixin):
    action: str = ActionName.NOOP.value
    target_type: Optional[str] = None
    target_name: Optional[str] = None
    day: Optional[int] = None
    slot: Optional[str] = None
    candidate_filter: Dict[str, Any] = field(default_factory=dict)
    local_edit: Dict[str, Any] = field(default_factory=dict)
    constraint_delta: Dict[str, Any] = field(default_factory=dict)
    tool_hint: str = ToolName.NONE.value
    reason: str = ""
    solver_hint: str = "none"
    priority: int = 3
    confidence: float = 0.0
    source: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolResult(DictMixin):
    tool_name: str
    status: str = "skipped"
    candidates: List[CandidatePlan] = field(default_factory=list)
    updated_pool: Optional[CandidatePool] = None
    logs: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    plan: Optional[Dict[str, Any]] = None
    intents: List[RepairIntent] = field(default_factory=list)
    score: Optional[ScoreReport] = None
    issues: List[Issue] = field(default_factory=list)
    changes: List[str] = field(default_factory=list)
    elapsed_seconds: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LoopState(DictMixin):
    task: TaskIR = field(default_factory=TaskIR)
    candidate_pool: CandidatePool = field(default_factory=CandidatePool)
    candidate_plans: List[CandidatePlan] = field(default_factory=list)
    best_plan: Optional[CandidatePlan] = None
    best_score: Optional[ScoreReport] = None
    rejected_candidates: List[CandidatePlan] = field(default_factory=list)
    loop_logs: List[Dict[str, Any]] = field(default_factory=list)
    no_improvement_rounds: int = 0
    tool_failures: List[Dict[str, Any]] = field(default_factory=list)
    failure_vector: FailureVector = field(default_factory=FailureVector)
    intents: List[RepairIntent] = field(default_factory=list)
    issues: List[Issue] = field(default_factory=list)
    tool_results: List[ToolResult] = field(default_factory=list)
    round_index: int = 0
    started_at: Optional[float] = None
    deadline: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def pool(self) -> CandidatePool:
        return self.candidate_pool

    @pool.setter
    def pool(self, value: CandidatePool) -> None:
        self.candidate_pool = value

    @property
    def candidates(self) -> List[CandidatePlan]:
        return self.candidate_plans

    @candidates.setter
    def candidates(self, value: List[CandidatePlan]) -> None:
        self.candidate_plans = value

    @property
    def incumbent(self) -> Optional[CandidatePlan]:
        return self.best_plan

    @incumbent.setter
    def incumbent(self, value: Optional[CandidatePlan]) -> None:
        self.best_plan = value

    @property
    def score(self) -> Optional[ScoreReport]:
        return self.best_score

    @score.setter
    def score(self, value: Optional[ScoreReport]) -> None:
        self.best_score = value


def _domain_key(domain: str) -> str:
    text = str(domain or "").strip().casefold()
    if text in {"hotels", "hotel", "accommodation", "accommodations"}:
        return "hotel"
    if text in {"attractions", "attraction"}:
        return "attraction"
    if text in {"restaurants", "restaurant", "meal", "meals"}:
        return "restaurant"
    if text in {"intercity", "train", "airplane", "flight"}:
        return "intercity"
    if text in {"innercity", "transport", "transportation"}:
        return "innercity"
    return text


def _records(value: Any) -> List[Dict[str, Any]]:
    if value is None:
        return []
    result = []
    for item in value:
        if isinstance(item, Mapping):
            result.append(dict(item))
        elif hasattr(item, "to_dict"):
            result.append(dict(item.to_dict()))
    return result


def _dedupe(records: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    result = []
    for record in records or []:
        identity = (
            str(record.get("id") or record.get("TrainID") or record.get("FlightID") or ""),
            str(record.get("name") or record.get("position") or ""),
            str(record.get("direction") or ""),
            str(record.get("mode") or record.get("type") or ""),
        )
        if identity in seen:
            continue
        seen.add(identity)
        result.append(dict(record))
    return result


def _record_matches(record: Mapping[str, Any], filters: Mapping[str, Any]) -> bool:
    if not filters:
        return True
    name = _text(record.get("name") or record.get("position"))
    record_blob = _text(_record_blob(record))
    if filters.get("name_contains") and not _matches_text(name, filters["name_contains"]):
        return False
    type_or_cuisine = filters.get("type_or_cuisine") or filters.get("type")
    if filters.get("required_name") and not _matches_text(name, filters["required_name"]):
        if not (type_or_cuisine and _matches_text(type_or_cuisine, filters["required_name"])):
            return False
    if type_or_cuisine:
        haystack = " ".join(
            _text(record.get(key))
            for key in ("type", "category", "cuisine", "restaurant_type", "feature", "featurehoteltype", "featureHotelType")
        )
        if not _matches_text(haystack, type_or_cuisine):
            return False
    if filters.get("feature"):
        haystack = " ".join(
            _text(record.get(key))
            for key in ("feature", "featurehoteltype", "featureHotelType")
        ) or record_blob
        if _text(filters["feature"]) == "homestay":
            haystack = " ".join([haystack, name])
        if not _matches_text(haystack, filters["feature"]):
            return False
    if filters.get("mode") and _text(filters["mode"]) != _text(record.get("mode") or record.get("type")):
        return False
    if filters.get("direction") and _text(filters["direction"]) != _text(record.get("direction")):
        return False
    if filters.get("near_poi"):
        if _text(record.get("near_poi")) != _text(filters["near_poi"]):
            return False
    if filters.get("max_distance_km") is not None:
        try:
            distance = float(record.get("distance_to_near_poi"))
            if distance > float(filters["max_distance_km"]):
                return False
        except (TypeError, ValueError):
            return False
    if filters.get("max_price") is not None:
        try:
            price = float(record.get("price") or record.get("cost") or 0.0)
            if price > float(filters["max_price"]):
                return False
        except (TypeError, ValueError):
            return False
    return True


def _text(value: Any) -> str:
    return str(value or "").strip().casefold()


def _matches_text(haystack: Any, needle: Any) -> bool:
    left = _text(haystack)
    right = _text(needle)
    if not right:
        return True
    if not left:
        return False
    if right in left or left in right:
        return True
    left_compact = "".join(ch for ch in left if ch.isalnum())
    right_compact = "".join(ch for ch in right if ch.isalnum())
    if right_compact and (right_compact in left_compact or left_compact in right_compact):
        return True
    left_signature = _token_signature(left)
    return bool(left_signature and left_signature == _token_signature(right))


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


def _record_blob(value: Any) -> str:
    if isinstance(value, Mapping):
        parts = []
        for key, item in value.items():
            if key in {"embedding", "vector"}:
                continue
            parts.append(str(key))
            parts.append(_record_blob(item))
        return " ".join(parts)
    if isinstance(value, (list, tuple, set)):
        return " ".join(_record_blob(item) for item in value)
    return str(value or "")


__all__ = [
    "ACTION_NAMES",
    "ISSUE_CATEGORIES",
    "SCORE_DIMENSIONS",
    "TOOL_NAMES",
    "ActionName",
    "CandidatePlan",
    "CandidatePool",
    "ConstraintIR",
    "FailureVector",
    "Issue",
    "IssueCategory",
    "LoopState",
    "OrGroupIR",
    "RepairIntent",
    "ScoreDimension",
    "ScoreReport",
    "TaskIR",
    "ToolName",
    "ToolResult",
]
