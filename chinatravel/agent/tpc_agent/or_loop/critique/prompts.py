"""Prompt builders for V2 critique."""

import json
from typing import Any, Mapping, Sequence

from ..core.ir import ACTION_NAMES, TOOL_NAMES


OUTPUT_SCHEMA = {
    "status": "ok|warning|skipped",
    "summary": "string",
    "diagnosis": "short failure diagnosis",
    "root_cause": "why the current plan or previous tool failed",
    "intents": [
        {
            "action": "string",
            "target_type": "attraction|restaurant|hotel|intercity|innercity|budget|time|candidate_pool|unknown",
            "target_name": "string or null",
            "day": 1,
            "slot": "breakfast|lunch|dinner|attraction|hotel|return|unknown|null",
            "candidate_filter": {},
            "local_edit": {},
            "constraint_delta": {},
            "tool_hint": "expand_candidates|local_search|milp|transport_repair|time_window_repair|budget_repair|none",
            "reason": "string",
            "priority": 1,
            "confidence": 0.0,
        }
    ],
    "repair_intents": "same shape as intents; use this when responding as a failure supervisor",
    "tool_gap": {
        "needed": False,
        "reason": "string",
        "missing_capability": "string",
        "suggested_tool_name": "string or null",
    },
    "warnings": [],
}


def build_critic_messages(payload: Mapping[str, Any]) -> list:
    return [
        {
            "role": "system",
            "content": (
                "You are a strict travel-plan critic. Do not write an itinerary. "
                "Do not invent POIs, hotels, restaurants, prices, route IDs, train IDs, "
                "or flight IDs. Return only JSON. Preserve all hard constraints first. "
                "After hard constraints pass, guide registered tools toward the preference "
                "targets: 4 attractions/day for DAV, 3 meals/day for DDR, and about 15 "
                "minutes average inner-city transport time for ATT when feasible."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "natural_language_query": payload.get("natural_language_query"),
                    "parsed_task": payload.get("parsed_task"),
                    "best_candidate_summary": payload.get("best_candidate_summary"),
                    "top_candidate_summaries": payload.get("top_candidate_summaries", []),
                    "deterministic_score_report": payload.get("deterministic_score_report"),
                    "preference_targets": payload.get("preference_targets"),
                    "preference_status": payload.get("preference_status"),
                    "failure_packet": payload.get("failure_packet"),
                    "candidate_pool_summary": payload.get("candidate_pool_summary"),
                    "allowed_actions": list(ACTION_NAMES),
                    "allowed_tool_hints": list(TOOL_NAMES) + ["milp", "none"],
                    "output_schema": OUTPUT_SCHEMA,
                },
                ensure_ascii=False,
            ),
        },
    ]


__all__ = ["OUTPUT_SCHEMA", "build_critic_messages"]
