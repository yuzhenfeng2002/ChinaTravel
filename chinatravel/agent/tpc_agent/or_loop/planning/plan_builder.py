"""Plan building and normalization helpers for V2."""

import copy
import math
from typing import Any, Dict, Mapping, Optional

from ..core.ir import CandidatePlan, CandidatePool, TaskIR


def empty_plan(task: TaskIR) -> Dict[str, Any]:
    days = max(1, int(task.days or 1))
    return {
        "people_number": max(1, int(task.people_number or 1)),
        "start_city": task.start_city,
        "target_city": task.target_city,
        "itinerary": [{"day": day, "activities": []} for day in range(1, days + 1)],
    }


def build_plan_json(task: TaskIR, selected: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    plan = empty_plan(task)
    selected = dict(selected or {})
    if selected.get("outbound_intercity"):
        plan["itinerary"][0]["activities"].append(_intercity_activity(selected["outbound_intercity"], task, "outbound"))
    if selected.get("hotel"):
        nights = max(1, int(task.days or 1) - 1)
        for day_index in range(min(nights, len(plan["itinerary"]))):
            plan["itinerary"][day_index]["activities"].append(_hotel_activity(selected["hotel"], task))
    if selected.get("return_intercity") and plan["itinerary"]:
        plan["itinerary"][-1]["activities"].append(_intercity_activity(selected["return_intercity"], task, "return"))
    return normalize_plan(plan, task)


def normalize_plan(plan: Mapping[str, Any], task: TaskIR, env_adapter: Any = None, use_legacy_repair: bool = True) -> Dict[str, Any]:
    current = copy.deepcopy(dict(plan or {}))
    current.setdefault("people_number", max(1, int(task.people_number or 1)))
    current.setdefault("start_city", task.start_city)
    current.setdefault("target_city", task.target_city)
    itinerary = current.get("itinerary")
    if not isinstance(itinerary, list) or not itinerary:
        current["itinerary"] = [{"day": day, "activities": []} for day in range(1, max(1, int(task.days or 1)) + 1)]
    for day_index, day in enumerate(current.get("itinerary", []) or [], start=1):
        if not isinstance(day, dict):
            current["itinerary"][day_index - 1] = {"day": day_index, "activities": []}
            day = current["itinerary"][day_index - 1]
        day["day"] = int(day.get("day") or day_index)
        if not isinstance(day.get("activities"), list):
            day["activities"] = []
        for activity in day["activities"]:
            _normalize_activity(activity, task)

    if use_legacy_repair:
        try:
            from ...or_bridge.repair import RepairEngine

            pool = CandidatePool()
            repaired = RepairEngine(env_adapter=getattr(env_adapter, "legacy", env_adapter), lang=getattr(env_adapter, "lang", "en")).repair(
                current,
                task,
                pool,
                max_rounds=1,
            )
            repaired_plan = repaired.metadata.get("plan_json") if repaired.metadata else None
            if isinstance(repaired_plan, Mapping):
                current = dict(repaired_plan)
        except Exception:
            pass
    return current


def candidate_plan_from_selected(task: TaskIR, label: str, selected: Mapping[str, Any], source: str) -> CandidatePlan:
    return CandidatePlan(
        label=label,
        source=source,
        plan=build_plan_json(task, selected),
        metadata={"selected": dict(selected or {})},
    )


def plan_to_json(candidate: Any) -> Dict[str, Any]:
    if isinstance(candidate, CandidatePlan):
        return dict(candidate.plan_json or {})
    if isinstance(candidate, Mapping):
        if isinstance(candidate.get("plan_json"), Mapping):
            return dict(candidate["plan_json"])
        if isinstance(candidate.get("plan"), Mapping):
            return dict(candidate["plan"])
        return dict(candidate)
    return {}


def _normalize_activity(activity: Dict[str, Any], task: TaskIR) -> None:
    activity_type = str(activity.get("type") or "attraction")
    activity["type"] = activity_type
    activity.setdefault("start_time", "09:00")
    activity.setdefault("end_time", "10:00")
    activity["price"] = _money(activity.get("price", activity.get("cost", 0.0)))
    activity["cost"] = _money(activity.get("cost", activity.get("price", 0.0)))
    if not isinstance(activity.get("transports"), list):
        activity["transports"] = []
    for segment in activity["transports"]:
        if not isinstance(segment, dict):
            continue
        segment.setdefault("start", "")
        segment.setdefault("end", "")
        segment.setdefault("mode", "walk")
        segment.setdefault("start_time", activity.get("start_time", "09:00"))
        segment.setdefault("end_time", activity.get("start_time", "09:00"))
        segment["price"] = _money(segment.get("price", segment.get("cost", 0.0)))
        segment["cost"] = _money(segment.get("cost", segment.get("price", 0.0)))
        segment["distance"] = _money(segment.get("distance", 0.0))
        if segment.get("mode") == "taxi":
            segment.setdefault("cars", max(1, math.ceil(max(1, int(task.people_number or 1)) / 4)))
    if activity_type in {"train", "airplane"}:
        activity.setdefault("start", task.start_city)
        activity.setdefault("end", task.target_city)
        activity.setdefault("tickets", max(1, int(task.people_number or 1)))
        if activity_type == "train":
            activity.setdefault("TrainID", str(activity.get("id") or activity.get("train_id") or ""))
        if activity_type == "airplane":
            activity.setdefault("FlightID", str(activity.get("id") or activity.get("flight_id") or ""))
    elif activity_type == "accommodation":
        activity.setdefault("position", "")
        room_type = int(activity.get("room_type") or (2 if int(task.people_number or 1) > 1 else 1))
        activity["room_type"] = room_type
        activity.setdefault("rooms", max(1, math.ceil(max(1, int(task.people_number or 1)) / max(1, room_type))))
    else:
        activity.setdefault("position", "")
        if activity_type in {"attraction", "breakfast", "lunch", "dinner"}:
            activity.setdefault("tickets", max(1, int(task.people_number or 1)))


def _intercity_activity(record: Mapping[str, Any], task: TaskIR, direction: str) -> Dict[str, Any]:
    mode = str(record.get("mode") or record.get("type") or "train")
    if mode == "flight":
        mode = "airplane"
    start = task.start_city if direction == "outbound" else task.target_city
    end = task.target_city if direction == "outbound" else task.start_city
    activity = {
        "type": mode,
        "start": record.get("start_city") or record.get("start") or start,
        "end": record.get("target_city") or record.get("end") or end,
        "start_time": record.get("begin_time") or record.get("start_time") or "08:00",
        "end_time": record.get("end_time") or "10:00",
        "price": _money(record.get("cost") or record.get("price") or 0.0),
        "cost": _money(record.get("cost") or record.get("price") or 0.0),
        "tickets": max(1, int(task.people_number or 1)),
        "transports": [],
        "direction": direction,
    }
    if mode == "train":
        activity["TrainID"] = str(record.get("TrainID") or record.get("id") or "TPC_V2_FALLBACK_TRAIN")
    if mode == "airplane":
        activity["FlightID"] = str(record.get("FlightID") or record.get("id") or "TPC_V2_FALLBACK_FLIGHT")
    return activity


def _hotel_activity(record: Mapping[str, Any], task: TaskIR) -> Dict[str, Any]:
    people = max(1, int(task.people_number or 1))
    room_type = int(record.get("room_type") or record.get("numbed") or (2 if people > 1 else 1))
    return {
        "type": "accommodation",
        "position": record.get("name") or record.get("position") or task.target_city,
        "room_type": room_type,
        "rooms": max(1, math.ceil(people / max(1, room_type))),
        "start_time": "21:00",
        "end_time": "23:00",
        "price": _money(record.get("price") or record.get("cost") or 0.0),
        "cost": _money(record.get("price") or record.get("cost") or 0.0),
        "transports": [],
    }


def _money(value: Any) -> float:
    try:
        parsed = float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return parsed if math.isfinite(parsed) else 0.0


__all__ = ["build_plan_json", "candidate_plan_from_selected", "empty_plan", "normalize_plan", "plan_to_json"]
