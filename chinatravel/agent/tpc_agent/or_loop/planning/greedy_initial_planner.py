"""Lightweight greedy initial planner for V2."""

from typing import Any, Dict, List, Mapping, Optional

from ..core.ir import CandidatePlan, CandidatePool, TaskIR
from .plan_builder import candidate_plan_from_selected


class GreedyInitialPlanner:
    def plan(self, task: TaskIR, pool: CandidatePool) -> CandidatePlan:
        selected: Dict[str, Any] = {}
        outbound = _first(pool.intercity_options, direction="outbound") or _first(pool.intercity_options)
        return_trip = _first(pool.intercity_options, direction="return")
        hotel = _first(pool.hotel_options)
        if outbound:
            selected["outbound_intercity"] = outbound
        if return_trip:
            selected["return_intercity"] = return_trip
        if hotel:
            selected["hotel"] = hotel
        candidate = candidate_plan_from_selected(task, "v2_greedy_initial", selected, "greedy_initial_planner")
        candidate.metadata["candidate_counts"] = {
            "intercity": len(pool.intercity_options),
            "hotels": len(pool.hotel_options),
            "restaurants": len(pool.restaurant_options),
            "attractions": len(pool.attraction_options),
        }
        return candidate


def _first(records: List[Mapping[str, Any]], direction: Optional[str] = None) -> Optional[Dict[str, Any]]:
    for record in records or []:
        if direction is None or record.get("direction") in (direction, "", None):
            return dict(record)
    return None


__all__ = ["GreedyInitialPlanner"]
