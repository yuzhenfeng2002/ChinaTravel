"""Editable plan, locks, and the add/delete/modify/query operations.

Every activity in the working copy carries a hidden integer ``_eid`` so that
operations keep pointing at the same activity while positions change.  Hidden
keys (``_eid``, ``_want``, ``_dur``, ``_mode``) are removed by ``EditPlan.clean``.

Operations never compute transports or times themselves: they only change which
activities exist, on which day, in which order, at which requested time and with
which incoming transport mode.  ``finisher.finish`` computes everything else.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

INTERCITY_TYPES = {"train", "airplane"}
MEAL_TYPES = {"breakfast", "lunch", "dinner"}
LOCAL_TYPES = MEAL_TYPES | {"attraction", "accommodation"}
MODES = {"taxi", "metro", "walk"}
LOCK_FIELDS = ("keep", "day", "time", "mode")
HIDDEN_KEYS = ("_eid", "_want", "_dur", "_mode", "_moved")

DEFAULT_MINUTES = {"attraction": 90, "breakfast": 45, "lunch": 60, "dinner": 60, "accommodation": 150}


# ----------------------------------------------------------------------------- time helpers

def to_min(value: Any) -> Optional[int]:
    text = str(value or "").strip()
    match = re.fullmatch(r"(\d{1,2}):(\d{2})", text)
    if not match:
        return None
    return int(match.group(1)) * 60 + int(match.group(2))


def fmt(minutes: Optional[int]) -> str:
    if minutes is None:
        return ""
    minutes = int(round(minutes))
    return "{:02d}:{:02d}".format(minutes // 60, minutes % 60)


def norm(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().casefold()


def main_mode(transports: Any) -> Optional[str]:
    modes = [str(seg.get("mode") or seg.get("type") or "").casefold() for seg in transports or [] if isinstance(seg, Mapping)]
    if not modes:
        return None
    if "taxi" in modes:
        return "taxi"
    if "metro" in modes:
        return "metro"
    return "walk"


def kind_of(activity: Mapping[str, Any]) -> str:
    return str(activity.get("type") or "").casefold()


def is_anchor(activity: Mapping[str, Any]) -> bool:
    return kind_of(activity) in INTERCITY_TYPES


# ----------------------------------------------------------------------------- locks

@dataclass
class ActivityLock:
    keep: bool = False
    day: Optional[int] = None
    time: Optional[Tuple[int, int]] = None
    mode: Optional[str] = None

    def empty(self) -> bool:
        return not (self.keep or self.day is not None or self.time is not None or self.mode)

    def describe(self) -> str:
        parts = []
        if self.keep:
            parts.append("keep")
        if self.day is not None:
            parts.append("day {}".format(self.day))
        if self.time is not None:
            parts.append("time {}-{}".format(fmt(self.time[0]), fmt(self.time[1])))
        if self.mode:
            parts.append("arrive by {}".format(self.mode))
        return ", ".join(parts)


@dataclass
class Locks:
    by_eid: Dict[int, ActivityLock] = field(default_factory=dict)
    order: List[Tuple[int, int]] = field(default_factory=list)

    def copy(self) -> "Locks":
        return copy.deepcopy(self)

    def of(self, eid: int) -> ActivityLock:
        return self.by_eid.get(eid) or ActivityLock()

    def edit(self, eid: int) -> ActivityLock:
        return self.by_eid.setdefault(eid, ActivityLock())

    def drop_empty(self) -> None:
        self.by_eid = {eid: lock for eid, lock in self.by_eid.items() if not lock.empty()}

    def count(self) -> int:
        return len([lock for lock in self.by_eid.values() if not lock.empty()]) + len(self.order)

    def to_log(self) -> Dict[str, Any]:
        return {
            "activities": {str(eid): lock.describe() for eid, lock in self.by_eid.items() if not lock.empty()},
            "order": [list(pair) for pair in self.order],
        }


# ----------------------------------------------------------------------------- editable plan

class EditPlan:
    def __init__(self, plan: Mapping[str, Any]):
        self.plan: Dict[str, Any] = copy.deepcopy(dict(plan))
        self.plan.setdefault("itinerary", [])
        self.last_placed: Optional[int] = None
        self._next = 1
        for day in self.days:
            day.setdefault("activities", [])
            for activity in day["activities"]:
                if "_eid" not in activity:
                    activity["_eid"] = self._new_eid()
                if not is_anchor(activity):
                    activity.setdefault("_want", to_min(activity.get("start_time")))
                    start, end = to_min(activity.get("start_time")), to_min(activity.get("end_time"))
                    if start is not None and end is not None and end > start:
                        activity.setdefault("_dur", end - start)
        existing = [a["_eid"] for _, _, a in self.iter_all()]
        self._next = max(existing + [0]) + 1

    def _new_eid(self) -> int:
        value = self._next
        self._next += 1
        return value

    def new_eid(self) -> int:
        return self._new_eid()

    def copy(self) -> "EditPlan":
        clone = EditPlan.__new__(EditPlan)
        clone.plan = copy.deepcopy(self.plan)
        clone._next = self._next
        clone.last_placed = None
        return clone

    @property
    def days(self) -> List[Dict[str, Any]]:
        return self.plan["itinerary"]

    def iter_all(self) -> Iterable[Tuple[int, int, Dict[str, Any]]]:
        for di, day in enumerate(self.days):
            for ai, activity in enumerate(day.get("activities", [])):
                yield di, ai, activity

    def find(self, eid: int) -> Optional[Tuple[int, int, Dict[str, Any]]]:
        for di, ai, activity in self.iter_all():
            if activity.get("_eid") == eid:
                return di, ai, activity
        return None

    def global_index(self, eid: int) -> Optional[int]:
        for index, (_, _, activity) in enumerate(self.iter_all()):
            if activity.get("_eid") == eid:
                return index
        return None

    def display_ids(self) -> Dict[str, int]:
        result = {}
        for di, ai, activity in self.iter_all():
            result["D{}.{}".format(di + 1, ai + 1)] = activity["_eid"]
        return result

    def has_place(self, kind: str, name: str, ignore_eid: Optional[int] = None) -> Optional[int]:
        """Return the eid of an existing activity with this place name (same domain)."""
        domain = "restaurant" if kind in MEAL_TYPES else kind
        for _, _, activity in self.iter_all():
            if activity.get("_eid") == ignore_eid or is_anchor(activity):
                continue
            other = "restaurant" if kind_of(activity) in MEAL_TYPES else kind_of(activity)
            if other == domain and norm(activity.get("position")) == norm(name):
                return activity["_eid"]
        return None

    def remove(self, eid: int) -> Optional[Dict[str, Any]]:
        found = self.find(eid)
        if not found:
            return None
        di, ai, activity = found
        del self.days[di]["activities"][ai]
        return activity

    def local_bounds(self, di: int) -> Tuple[int, int]:
        """Index range [lo, hi) where local activities may be placed on day di."""
        activities = self.days[di]["activities"]
        lo = 1 if activities and di == 0 and is_anchor(activities[0]) else 0
        hi = len(activities)
        if activities and di == len(self.days) - 1 and is_anchor(activities[-1]) and hi - 1 >= lo:
            hi -= 1
        return lo, hi

    def place(self, di: int, activity: Dict[str, Any], after: Optional[int] = None, before: Optional[int] = None,
              start: Optional[int] = None) -> str:
        """Insert activity into day di. Returns a note when the position was adjusted."""
        activities = self.days[di]["activities"]
        lo, hi = self.local_bounds(di)
        if kind_of(activity) == "accommodation":
            activities.insert(hi, activity)
            return ""
        # The hotel stays the last local activity of its day.
        for index in range(lo, hi):
            if kind_of(activities[index]) == "accommodation":
                hi = index
                break
        if after is not None or before is not None:
            target = after if after is not None else before
            index = next((i for i, a in enumerate(activities) if a.get("_eid") == target), None)
            if index is None:
                raise EditError("reference activity is not on day {}".format(di + 1))
            position = index + 1 if after is not None else index
        elif start is not None:
            position = hi
            for index in range(lo, hi):
                want = activities[index].get("_want")
                current = want if want is not None else to_min(activities[index].get("start_time"))
                if current is not None and current > start:
                    position = index
                    break
        else:
            position = hi
        clamped = min(max(position, lo), hi)
        activities.insert(clamped, activity)
        if clamped != position:
            return "position adjusted to stay after the arrival and before the hotel/departure"
        return ""

    def clean(self) -> Dict[str, Any]:
        plan = copy.deepcopy(self.plan)
        for day in plan.get("itinerary", []):
            for activity in day.get("activities", []):
                for key in HIDDEN_KEYS:
                    activity.pop(key, None)
        return plan


class EditError(Exception):
    pass


# ----------------------------------------------------------------------------- lock checking

def check_locks(eplan: EditPlan, locks: Locks) -> List[str]:
    problems = []
    for eid, lock in locks.by_eid.items():
        if lock.empty():
            continue
        found = eplan.find(eid)
        if not found:
            if lock.keep or lock.day is not None or lock.time is not None:
                problems.append("locked activity #{} was removed".format(eid))
            continue
        di, _, activity = found
        name = activity.get("position") or activity.get("type")
        if lock.day is not None and di + 1 != lock.day:
            problems.append("{} is locked to day {} but is on day {}".format(name, lock.day, di + 1))
        if lock.time is not None:
            start, end = to_min(activity.get("start_time")), to_min(activity.get("end_time"))
            if (start, end) != tuple(lock.time):
                problems.append("{} is locked to {}-{} but is at {}-{}".format(
                    name, fmt(lock.time[0]), fmt(lock.time[1]), activity.get("start_time"), activity.get("end_time")))
        if lock.mode and activity.get("transports") and main_mode(activity.get("transports")) != lock.mode:
            problems.append("{} must be reached by {}".format(name, lock.mode))
    for first, second in locks.order:
        a, b = eplan.global_index(first), eplan.global_index(second)
        if a is None or b is None:
            problems.append("an activity in an order lock was removed")
        elif not a < b:
            problems.append("order lock broken (#{} must come before #{})".format(first, second))
    return problems


# ----------------------------------------------------------------------------- operations

OP_ALIASES = {
    "add": "insert", "insert": "insert",
    "delete": "delete", "remove": "delete",
    "move": "move",
    "set_time": "set_time", "settime": "set_time", "retime": "set_time",
    "replace": "replace", "swap_place": "replace",
    "set_mode": "set_mode", "mode": "set_mode",
    "lock": "lock", "unlock": "unlock",
    "order": "order", "lock_order": "order",
    "query": "query", "search": "query",
}


@dataclass
class OpResult:
    index: int
    op: str
    status: str
    message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"i": self.index, "op": self.op, "status": self.status, "msg": self.message}


def apply_ops(
    eplan: EditPlan,
    locks: Locks,
    ops: Sequence[Mapping[str, Any]],
    id_map: Mapping[str, int],
    resolver: Any,
    max_ops: int = 24,
    chain: Optional[Dict[int, int]] = None,
) -> Tuple[EditPlan, Locks, List[OpResult], List[Dict[str, Any]]]:
    """Apply operations to copies of the plan and locks.

    Invalid operations are skipped with an error message; valid ones are applied in order.
    Ids refer to the plan as shown, so several operations placed "after" the same activity
    keep the order in which they are listed: ``chain`` maps that activity to the one most
    recently placed after it (pass the same dict across calls to keep this across calls).
    """
    chain = {} if chain is None else chain
    plan = eplan.copy()
    new_locks = locks.copy()
    results: List[OpResult] = []
    queries: List[Dict[str, Any]] = []
    for index, raw in enumerate(list(ops or [])[:max_ops]):
        if not isinstance(raw, Mapping):
            results.append(OpResult(index, "?", "error", "operation must be an object"))
            continue
        name = OP_ALIASES.get(str(raw.get("op") or raw.get("action") or "").strip().casefold())
        if not name:
            results.append(OpResult(index, str(raw.get("op")), "error", "unknown operation"))
            continue
        try:
            if name == "query":
                found = resolver.query(raw)
                queries.append({"query": {k: v for k, v in raw.items() if k != "op"}, "results": found})
                results.append(OpResult(index, name, "ok", "{} result(s), shown next round".format(len(found))))
                continue
            # Each operation is atomic: it is applied to copies and kept only if it succeeds.
            trial_plan, trial_locks = plan.copy(), new_locks.copy()
            anchor = id_map.get(str(raw.get("after") or "").strip().upper()) if name in ("insert", "move") else None
            if anchor is not None and anchor in chain:
                anchor_found, last_found = trial_plan.find(anchor), trial_plan.find(chain[anchor])
                if anchor_found and last_found and anchor_found[0] == last_found[0]:
                    raw = dict(raw)
                    raw["_after_eid"] = chain[anchor]
            trial_plan.last_placed = None
            message = _APPLY[name](trial_plan, trial_locks, raw, id_map, resolver)
            if anchor is not None and trial_plan.last_placed is not None:
                chain[anchor] = trial_plan.last_placed
            plan, new_locks = trial_plan, trial_locks
            results.append(OpResult(index, name, "ok", message or ""))
        except EditError as exc:
            results.append(OpResult(index, name, "error", str(exc)))
        except Exception as exc:  # never let a malformed operation stop the stage
            results.append(OpResult(index, name, "error", "{}: {}".format(type(exc).__name__, exc)))
    new_locks.drop_empty()
    return plan, new_locks, results, queries


def _ref(raw: Mapping[str, Any], key: str, id_map: Mapping[str, int], required: bool = True) -> Optional[int]:
    if raw.get("_{}_eid".format(key)) is not None:
        return int(raw["_{}_eid".format(key)])
    value = raw.get(key)
    if value in (None, "", "start", "end"):
        if required:
            raise EditError("missing '{}'".format(key))
        return None
    text = str(value).strip().upper()
    if text not in id_map:
        raise EditError("unknown id {}".format(value))
    return id_map[text]


def _day(raw: Mapping[str, Any], plan: EditPlan, default: Optional[int] = None) -> int:
    value = raw.get("day") if raw.get("day") not in (None, "") else default
    try:
        day = int(value)
    except (TypeError, ValueError):
        raise EditError("missing or invalid 'day'")
    if not 1 <= day <= len(plan.days):
        raise EditError("day must be between 1 and {}".format(len(plan.days)))
    return day


def _day_of(plan: EditPlan, eid: Optional[int]) -> Optional[int]:
    if eid is None:
        return None
    found = plan.find(eid)
    return found[0] + 1 if found else None


def _time(raw: Mapping[str, Any], key: str) -> Optional[int]:
    if raw.get(key) in (None, ""):
        return None
    value = to_min(raw.get(key))
    if value is None:
        raise EditError("'{}' must look like HH:MM".format(key))
    return value


def _lock_fields(raw: Mapping[str, Any]) -> List[str]:
    value = raw.get("lock") if "lock" in raw else raw.get("fields")
    if value in (None, False, ""):
        return []
    if value is True:
        return ["keep", "day", "time"]
    if isinstance(value, str):
        value = [part.strip() for part in value.split(",")]
    fields = [str(item).strip().casefold() for item in value or []]
    bad = [item for item in fields if item not in LOCK_FIELDS]
    if bad:
        raise EditError("unknown lock field(s) {}; use {}".format(bad, list(LOCK_FIELDS)))
    return fields


def _apply_lock(plan: EditPlan, locks: Locks, eid: int, fields: Sequence[str], raw: Mapping[str, Any]) -> None:
    found = plan.find(eid)
    if not found:
        raise EditError("activity to lock no longer exists")
    di, _, activity = found
    lock = locks.edit(eid)
    for name in fields:
        if name == "keep":
            lock.keep = True
        elif name == "day":
            lock.day = di + 1
        elif name == "time":
            start = _time(raw, "start")
            end = _time(raw, "end")
            if start is None:
                start = activity.get("_want") if activity.get("_want") is not None else to_min(activity.get("start_time"))
            if end is None:
                duration = activity.get("_dur") or DEFAULT_MINUTES.get(kind_of(activity), 60)
                end = start + duration if start is not None else None
            if start is None or end is None or end <= start:
                raise EditError("time lock needs a valid start and end")
            lock.time = (start, end)
            activity["_want"] = start
            activity["_dur"] = end - start
        elif name == "mode":
            mode = str(raw.get("mode") or activity.get("_mode") or main_mode(activity.get("transports")) or "").casefold()
            if mode not in MODES:
                raise EditError("mode lock needs mode taxi, metro or walk")
            lock.mode = mode
            activity["_mode"] = mode


def _check_editable(locks: Locks, eid: int, activity: Mapping[str, Any], what: str) -> None:
    if is_anchor(activity) and what != "mode":
        raise EditError("intercity arrival/departure cannot be changed")
    lock = locks.of(eid)
    if what == "delete" and (lock.keep or lock.day is not None or lock.time is not None):
        raise EditError("activity is locked ({}); unlock it first".format(lock.describe()))
    if what == "delete" and any(eid in pair for pair in locks.order):
        raise EditError("activity is part of an order lock; unlock it first")
    if what == "replace" and lock.keep:
        raise EditError("activity is locked (keep); unlock it first")
    if what == "move_day" and lock.day is not None:
        raise EditError("activity is locked to day {}; unlock it first".format(lock.day))
    if what == "time" and lock.time is not None:
        raise EditError("activity time is locked; unlock it first")
    if what == "mode" and lock.mode:
        raise EditError("arrival mode is locked; unlock it first")


def _op_insert(plan: EditPlan, locks: Locks, raw: Mapping[str, Any], id_map: Mapping[str, int], resolver: Any) -> str:
    kind = str(raw.get("kind") or raw.get("type") or "").casefold()
    if kind in {"restaurant", "meal"}:
        kind = str(raw.get("meal") or "").casefold()
    if kind in {"hotel", "stay"}:
        kind = "accommodation"
    if kind not in LOCAL_TYPES:
        raise EditError("kind must be attraction, breakfast, lunch, dinner or accommodation")
    name = str(raw.get("name") or "").strip()
    record = resolver.find(kind, name)
    if record is None:
        raise EditError("'{}' is not a known {} in {}".format(name, "restaurant" if kind in MEAL_TYPES else kind, resolver.city))
    canonical = resolver.record_name(record)
    if kind != "accommodation":
        existing = plan.has_place(kind, canonical)
        if existing is not None:
            raise EditError("'{}' is already in the plan; move it instead (no repeats allowed)".format(canonical))
    after = _ref(raw, "after", id_map, required=False)
    before = _ref(raw, "before", id_map, required=False)
    day = _day(raw, plan, default=_day_of(plan, after if after is not None else before))
    if kind == "accommodation":
        if day == len(plan.days):
            raise EditError("no hotel is needed on the last day")
        if any(kind_of(a) == "accommodation" for a in plan.days[day - 1]["activities"]):
            raise EditError("day {} already has a hotel; use replace".format(day))
    activity = resolver.make(record, kind)
    activity["_eid"] = plan.new_eid()
    start, end = _time(raw, "start"), _time(raw, "end")
    activity["_want"] = start
    duration = (end - start) if (start is not None and end is not None and end > start) else resolver.default_minutes(record, kind)
    activity["_dur"] = duration
    mode = str(raw.get("mode") or "").casefold()
    if mode:
        if mode not in MODES:
            raise EditError("mode must be taxi, metro or walk")
        activity["_mode"] = mode
    note = plan.place(day - 1, activity, after=after, before=before, start=start)
    plan.last_placed = activity["_eid"]
    _apply_lock(plan, locks, activity["_eid"], _lock_fields(raw), raw)
    return "added {} on day {}{}".format(canonical, day, "; " + note if note else "")


def _op_delete(plan: EditPlan, locks: Locks, raw: Mapping[str, Any], id_map: Mapping[str, int], resolver: Any) -> str:
    eid = _ref(raw, "id", id_map)
    found = plan.find(eid)
    if not found:
        raise EditError("activity already removed")
    di, _, activity = found
    _check_editable(locks, eid, activity, "delete")
    if kind_of(activity) == "accommodation" and di < len(plan.days) - 1:
        raise EditError("every night needs a hotel; use replace instead")
    plan.remove(eid)
    locks.by_eid.pop(eid, None)
    return "removed {}".format(activity.get("position"))


def _op_move(plan: EditPlan, locks: Locks, raw: Mapping[str, Any], id_map: Mapping[str, int], resolver: Any) -> str:
    eid = _ref(raw, "id", id_map)
    found = plan.find(eid)
    if not found:
        raise EditError("activity no longer exists")
    di, _, activity = found
    if is_anchor(activity) or kind_of(activity) == "accommodation":
        raise EditError("only attractions and meals can be moved")
    after = _ref(raw, "after", id_map, required=False)
    before = _ref(raw, "before", id_map, required=False)
    reference_day = _day_of(plan, after if after is not None else before)
    day = _day(raw, plan, default=reference_day if reference_day is not None else di + 1)
    if day != di + 1:
        _check_editable(locks, eid, activity, "move_day")
    start = _time(raw, "start")
    if start is not None:
        _check_editable(locks, eid, activity, "time")
    if eid in (after, before):
        raise EditError("cannot place an activity relative to itself")
    plan.remove(eid)
    activity["_want"] = start
    end = _time(raw, "end")
    if start is not None and end is not None and end > start:
        activity["_dur"] = end - start
    activity["transports"] = []
    activity["_moved"] = True
    note = plan.place(day - 1, activity, after=after, before=before, start=start)
    plan.last_placed = eid
    _apply_lock(plan, locks, eid, _lock_fields(raw), raw)
    return "moved {} to day {}{}".format(activity.get("position"), day, "; " + note if note else "")


def _op_set_time(plan: EditPlan, locks: Locks, raw: Mapping[str, Any], id_map: Mapping[str, int], resolver: Any) -> str:
    eid = _ref(raw, "id", id_map)
    found = plan.find(eid)
    if not found:
        raise EditError("activity no longer exists")
    _, _, activity = found
    _check_editable(locks, eid, activity, "time")
    start, end = _time(raw, "start"), _time(raw, "end")
    if start is None:
        raise EditError("set_time needs 'start'")
    activity["_want"] = start
    if end is not None:
        if end <= start:
            raise EditError("end must be after start")
        activity["_dur"] = end - start
    _apply_lock(plan, locks, eid, _lock_fields(raw), raw)
    return "set {} to start {}".format(activity.get("position"), fmt(start))


def _op_replace(plan: EditPlan, locks: Locks, raw: Mapping[str, Any], id_map: Mapping[str, int], resolver: Any) -> str:
    eid = _ref(raw, "id", id_map)
    found = plan.find(eid)
    if not found:
        raise EditError("activity no longer exists")
    di, ai, activity = found
    _check_editable(locks, eid, activity, "replace")
    kind = kind_of(activity)
    name = str(raw.get("name") or "").strip()
    record = resolver.find(kind, name)
    if record is None:
        raise EditError("'{}' is not a known {} in {}".format(name, "restaurant" if kind in MEAL_TYPES else kind, resolver.city))
    canonical = resolver.record_name(record)
    if kind != "accommodation" and plan.has_place(kind, canonical, ignore_eid=eid) is not None:
        raise EditError("'{}' is already in the plan (no repeats allowed)".format(canonical))
    fresh = resolver.make(record, kind)
    for key in ("_eid", "_want", "_mode"):
        if key in activity:
            fresh[key] = activity[key]
    fresh["_dur"] = activity.get("_dur") if kind == "accommodation" else resolver.default_minutes(record, kind)
    if _time(raw, "start") is not None:
        fresh["_want"] = _time(raw, "start")
    plan.days[di]["activities"][ai] = fresh
    _apply_lock(plan, locks, eid, _lock_fields(raw), raw)
    return "replaced {} with {}".format(activity.get("position"), canonical)


def _op_set_mode(plan: EditPlan, locks: Locks, raw: Mapping[str, Any], id_map: Mapping[str, int], resolver: Any) -> str:
    eid = _ref(raw, "id", id_map)
    found = plan.find(eid)
    if not found:
        raise EditError("activity no longer exists")
    di, ai, activity = found
    if is_anchor(activity) and not (di == len(plan.days) - 1 and ai == len(plan.days[di]["activities"]) - 1):
        raise EditError("the arrival flight/train has no in-city transport")
    _check_editable(locks, eid, activity, "mode")
    mode = str(raw.get("mode") or "").casefold()
    if mode not in MODES:
        raise EditError("mode must be taxi, metro or walk")
    activity["_mode"] = mode
    fields = _lock_fields(raw)
    _apply_lock(plan, locks, eid, fields, raw)
    return "trip to {} set to {}".format(activity.get("position") or activity.get("start"), mode)


def _op_lock(plan: EditPlan, locks: Locks, raw: Mapping[str, Any], id_map: Mapping[str, int], resolver: Any) -> str:
    eid = _ref(raw, "id", id_map)
    fields = _lock_fields(raw) or ["keep"]
    found = plan.find(eid)
    if found and is_anchor(found[2]) and fields != ["mode"]:
        raise EditError("intercity arrival/departure is already fixed")
    _apply_lock(plan, locks, eid, fields, raw)
    return "locked {}".format(", ".join(fields))


def _op_unlock(plan: EditPlan, locks: Locks, raw: Mapping[str, Any], id_map: Mapping[str, int], resolver: Any) -> str:
    eid = _ref(raw, "id", id_map)
    fields = _lock_fields(raw) or list(LOCK_FIELDS)
    lock = locks.edit(eid)
    for name in fields:
        if name == "keep":
            lock.keep = False
        elif name == "day":
            lock.day = None
        elif name == "time":
            lock.time = None
        elif name == "mode":
            lock.mode = None
    if "keep" in fields or "day" in fields:
        locks.order = [pair for pair in locks.order if eid not in pair]
    return "unlocked {}".format(", ".join(fields))


def _op_order(plan: EditPlan, locks: Locks, raw: Mapping[str, Any], id_map: Mapping[str, int], resolver: Any) -> str:
    first = _ref(raw, "before", id_map)
    second = _ref(raw, "after", id_map)
    if first == second:
        raise EditError("order needs two different activities")
    if (first, second) not in locks.order:
        locks.order.append((first, second))
    return "order locked"


_APPLY = {
    "insert": _op_insert,
    "delete": _op_delete,
    "move": _op_move,
    "set_time": _op_set_time,
    "replace": _op_replace,
    "set_mode": _op_set_mode,
    "lock": _op_lock,
    "unlock": _op_unlock,
    "order": _op_order,
}


# ----------------------------------------------------------------------------- view

def render_plan(eplan: EditPlan, locks: Locks, annotate: Any = None) -> Tuple[str, Dict[str, int]]:
    id_map = eplan.display_ids()
    reverse = {eid: key for key, eid in id_map.items()}
    lines: List[str] = []
    totals = {"intercity": 0.0, "accommodation": 0.0, "attraction": 0.0, "meals": 0.0, "in-city transport": 0.0}
    for di, day in enumerate(eplan.days):
        day_lines = []
        day_cost = 0.0
        for ai, activity in enumerate(day.get("activities", [])):
            key = "D{}.{}".format(di + 1, ai + 1)
            kind = kind_of(activity)
            cost = float(activity.get("cost") or 0.0)
            transport_cost = sum(float(seg.get("cost") or 0.0) for seg in activity.get("transports") or [])
            day_cost += cost + transport_cost
            totals["in-city transport"] += transport_cost
            if kind in INTERCITY_TYPES:
                totals["intercity"] += cost
                ident = activity.get("TrainID") or activity.get("FlightID") or ""
                text = "{} {} {} {} -> {} {}-{} | cost {:.2f} [fixed]".format(
                    key, kind, ident, activity.get("start"), activity.get("end"),
                    activity.get("start_time"), activity.get("end_time"), cost)
            else:
                if kind == "accommodation":
                    totals["accommodation"] += cost
                elif kind == "attraction":
                    totals["attraction"] += cost
                else:
                    totals["meals"] += cost
                text = '{} {} "{}" {}-{} | cost {:.2f}'.format(
                    key, kind, activity.get("position"), activity.get("start_time"), activity.get("end_time"), cost)
                if annotate is not None:
                    try:
                        extra = annotate(activity)
                    except Exception:
                        extra = ""
                    if extra:
                        text += " | " + extra
            mode = main_mode(activity.get("transports"))
            if mode:
                legs = activity.get("transports") or []
                text += " | arrive by {} {}-{} (cost {:.2f})".format(
                    mode, legs[0].get("start_time"), legs[-1].get("end_time"), transport_cost)
            lock = locks.of(activity.get("_eid"))
            described = lock.describe()
            if described:
                text += " [locked: {}]".format(described)
            day_lines.append("  " + text)
        lines.append("Day {} (cost {:.2f})".format(di + 1, day_cost))
        lines.extend(day_lines)
    total = sum(totals.values())
    lines.append("TOTAL COST {:.2f} = ".format(total) + ", ".join("{} {:.2f}".format(k, v) for k, v in totals.items()))
    order_lines = []
    for first, second in locks.order:
        if first in reverse and second in reverse:
            order_lines.append("{} before {}".format(reverse[first], reverse[second]))
    if order_lines:
        lines.append("ORDER LOCKS: " + "; ".join(order_lines))
    return "\n".join(lines), id_map


__all__ = [
    "ActivityLock",
    "EditError",
    "EditPlan",
    "Locks",
    "apply_ops",
    "check_locks",
    "fmt",
    "is_anchor",
    "kind_of",
    "main_mode",
    "render_plan",
    "to_min",
]
