"""Compute-only finisher.

It keeps every decision made by the plan and the locks: which activities exist,
their day, their order, locked times and locked or chosen transport modes.  It
only computes what follows from those decisions: the in-city transport legs
(from the same route tool the official checker uses), start/end times, and costs.

Unlocked activities start at the earliest feasible time that is not earlier than
their requested time (the original time for untouched activities).  When a
decision cannot be honoured (a locked time cannot be reached, an attraction
would run past closing, a meal falls outside its window, the departure would be
missed), the finisher does not change the decision; it reports a conflict.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from ..tools import final_repair as _fr
from ..tools import replace_entity as _re
from ..tools.base import ToolContext
from .catalog import Catalog
from .plan_ops import (
    DEFAULT_MINUTES,
    MEAL_TYPES,
    EditPlan,
    Locks,
    fmt,
    is_anchor,
    kind_of,
    main_mode,
    norm,
    to_min,
)

# Official common-sense meal windows: a meal must start before the upper bound
# and end after the lower bound.  The finisher schedules meals inside them.
MEAL_WINDOWS = {"breakfast": (6 * 60, 9 * 60), "lunch": (11 * 60, 14 * 60), "dinner": (17 * 60, 20 * 60)}
DAY_START_DEPARTURE = 7 * 60 + 30


def _label(day: int, activity: Dict[str, Any]) -> str:
    return 'day {} "{}"'.format(day, activity.get("position") or activity.get("type"))


class Finisher:
    def __init__(self, context: ToolContext, catalog: Catalog):
        self.context = context
        self.catalog = catalog
        try:
            self.preferred = list(_re._preferred_innercity_modes(context))
        except Exception:
            self.preferred = ["taxi", "metro", "walk"]

    # -- transport legs
    def _route(self, start: str, end: str, depart: int, mode: str) -> List[Dict[str, Any]]:
        try:
            segments = _re._raw_goto(self.context, start, end, fmt(depart), mode)
            return _re._canonicalize_innercity_segments(self.context, segments, mode)
        except Exception:
            return []

    def leg(self, activity: Dict[str, Any], start: str, end: str, depart: int, locked_mode: Optional[str]) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        old = activity.get("transports") or []
        wanted = locked_mode or activity.get("_mode")
        if old and not activity.get("_moved"):
            same_ends = norm(old[0].get("start")) == norm(start) and norm(old[-1].get("end")) == norm(end)
            same_time = to_min(old[0].get("start_time")) == depart
            if same_ends and same_time and (not wanted or main_mode(old) == wanted):
                return old, main_mode(old)
        modes: List[str] = []
        if wanted:
            modes.append(wanted)
        elif old and main_mode(old):
            modes.append(main_mode(old))
        if not locked_mode:
            modes.extend(self.preferred)
        tried = set()
        for mode in modes:
            if mode in tried:
                continue
            tried.add(mode)
            legs = self._route(start, end, depart, mode)
            if legs:
                return legs, mode
        return [], None

    # -- main pass
    def finish(self, eplan: EditPlan, locks: Locks) -> Tuple[EditPlan, List[str]]:
        plan = eplan.copy()
        conflicts: List[str] = []
        days = plan.days
        previous_position: Optional[str] = None
        for di, day in enumerate(days):
            activities = day.get("activities", [])
            previous_end: Optional[int] = None
            for meal in MEAL_WINDOWS:
                if sum(1 for a in activities if kind_of(a) == meal) > 1:
                    conflicts.append("day {} has more than one {}".format(di + 1, meal))
            for ai, activity in enumerate(activities):
                key = di + 1
                lock = locks.of(activity.get("_eid"))
                if is_anchor(activity):
                    location = _re._activity_location(activity, self.context)
                    if di == 0 and ai == 0:
                        activity["transports"] = []
                        previous_position = location
                        previous_end = to_min(activity.get("end_time"))
                        continue
                    departure = to_min(activity.get("start_time"))
                    if previous_position and location and norm(previous_position) != norm(location):
                        old = activity.get("transports") or []
                        if previous_end is not None:
                            depart = previous_end
                        elif old and to_min(old[0].get("start_time")) is not None:
                            depart = to_min(old[0].get("start_time"))
                        else:
                            depart = max(0, (departure or 0) - 120)
                        legs, _ = self.leg(activity, previous_position, location, depart, lock.mode)
                        if legs and previous_end is None and departure is not None:
                            # Nothing earlier on this day: leaving earlier is free, so do it if needed.
                            late = (to_min(legs[-1].get("end_time")) or 0) - departure
                            if late > 0:
                                earlier = max(0, depart - late - 10)
                                retry, _ = self.leg(activity, previous_position, location, earlier, lock.mode)
                                if retry and (to_min(retry[-1].get("end_time")) or 0) <= departure:
                                    legs = retry
                        if not legs:
                            conflicts.append("{}: no {} route to {}".format(_label(key, activity), lock.mode or "", location))
                        else:
                            activity["transports"] = legs
                            arrive = to_min(legs[-1].get("end_time"))
                            if departure is not None and arrive is not None and arrive > departure:
                                conflicts.append("{}: you would reach {} at {}, after the {} departure".format(
                                    _label(key, activity), location, fmt(arrive), activity.get("start_time")))
                    else:
                        activity["transports"] = []
                    previous_position = location
                    previous_end = to_min(activity.get("end_time"))
                    continue

                kind = kind_of(activity)
                position = str(activity.get("position") or "")
                record = self.catalog.record_for_activity(activity)
                arrive: Optional[int] = None
                if previous_position and norm(previous_position) != norm(position):
                    if previous_end is not None:
                        depart = previous_end
                    else:
                        old = activity.get("transports") or []
                        depart = to_min(old[0].get("start_time")) if old and not activity.get("_moved") else None
                        want = lock.time[0] if lock.time else activity.get("_want")
                        if depart is None:
                            depart = DAY_START_DEPARTURE
                            if want is not None and want < depart + 30:
                                depart = max(5 * 60, want - 60)
                        elif want is not None and want < depart:
                            depart = max(5 * 60, want - 60)
                    legs, _ = self.leg(activity, previous_position, position, depart, lock.mode)
                    if legs and previous_end is None:
                        # First trip of the day: if it arrives after the wanted start, leave earlier.
                        want = lock.time[0] if lock.time else activity.get("_want")
                        arrival = to_min(legs[-1].get("end_time"))
                        if want is not None and arrival is not None and arrival > want:
                            earlier = max(0, depart - (arrival - want) - 5)
                            retry, _ = self.leg(activity, previous_position, position, earlier, lock.mode)
                            if retry and (to_min(retry[-1].get("end_time")) or 0) <= want:
                                legs = retry
                    if not legs:
                        conflicts.append("{}: no {}route from {}".format(
                            _label(key, activity), (lock.mode + " ") if lock.mode else "", previous_position))
                        activity["transports"] = []
                        arrive = depart
                    else:
                        activity["transports"] = legs
                        arrive = to_min(legs[-1].get("end_time"))
                else:
                    activity["transports"] = []
                    arrive = previous_end

                duration = int(activity.get("_dur") or self.catalog.default_minutes(record or {}, kind) or DEFAULT_MINUTES.get(kind, 60))
                hours = self.catalog.hours(record) if kind != "accommodation" else None
                window = MEAL_WINDOWS.get(kind)
                earliest = arrive if arrive is not None else 6 * 60
                if lock.time is not None:
                    start, end = lock.time
                    if start < earliest:
                        conflicts.append("{}: locked start {} but earliest arrival is {}".format(_label(key, activity), fmt(start), fmt(earliest)))
                else:
                    floor = earliest
                    if hours:
                        floor = max(floor, hours[0])
                    if window:
                        floor = max(floor, window[0])
                    want = activity.get("_want")
                    start = max(floor, want) if want is not None else floor
                    end = start + duration
                if hours and (start < hours[0] or end > hours[1]):
                    conflicts.append("{}: open {}-{}, but the visit would be {}-{}".format(
                        _label(key, activity), fmt(hours[0]), fmt(hours[1]), fmt(start), fmt(end)))
                if window and not (start < window[1] and end > window[0]):
                    conflicts.append("{}: {} must start before {} (scheduled {}-{})".format(
                        _label(key, activity), kind, fmt(window[1]), fmt(start), fmt(end)))
                activity["start_time"] = fmt(start)
                activity["end_time"] = fmt(end)
                previous_end = end
                previous_position = position
        try:
            _fr._normalize_innercity_transport_costs(plan.plan, self.context)
            _fr._normalize_accommodation_facts(plan.plan, self.context)
        except Exception as exc:
            conflicts.append("cost normalisation failed: {}".format(exc))
        for _, _, activity in plan.iter_all():
            activity.pop("_moved", None)
        return plan, conflicts


__all__ = ["Finisher", "MEAL_WINDOWS"]
