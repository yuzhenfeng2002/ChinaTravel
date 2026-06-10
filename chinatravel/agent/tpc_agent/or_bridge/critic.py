"""Advisory LLM critic for TPCAgent portfolio refinement.

The critic never edits plans. It only returns structured repair intents from a
fixed enum; the deterministic refinement engine routes those intents and scores
all resulting candidates.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from .ir import TaskIR
from .refinement import CriticReport, RepairIntent, env_float, env_int
from .utils import clean_text, normalize_token, to_jsonable


ALLOWED_ACTIONS = {
    "no_change",
    "replace_closed_attraction",
    "remove_duplicate_attraction",
    "repair_transport_chain",
    "force_required_attraction",
    "force_required_restaurant",
    "remove_forbidden_attraction",
    "remove_forbidden_hotel",
    "replace_restaurant_for_required_name",
    "replace_restaurant_for_required_type",
    "remove_forbidden_restaurant",
    "fix_meal_time",
    "replace_hotel_for_required_name",
    "replace_hotel_for_feature",
    "replace_hotel_for_room_type",
    "replace_hotel_for_requirement",
    "fix_intercity_mode_or_budget",
    "fix_innercity_mode",
    "reduce_innercity_budget",
    "enforce_time_window",
    "reduce_total_budget",
    "use_milp_for_global_reselection",
    "use_local_search_for_point_repair",
    "uncertain",
}

ALLOWED_SOLVER_HINTS = {"local", "milp", "either", "none"}
ALLOWED_TARGET_TYPES = {
    "attraction",
    "restaurant",
    "hotel",
    "intercity",
    "innercity",
    "time",
    "budget",
    "unknown",
}
ALLOWED_SLOTS = {
    "breakfast",
    "lunch",
    "dinner",
    "attraction",
    "hotel",
    "return",
    "unknown",
}


class LLMCritic:
    def __init__(self, backbone_llm: Any, enabled: bool, lang: str = "en") -> None:
        self.backbone_llm = backbone_llm
        self.enabled = bool(enabled)
        self.lang = lang
        self.temperature = env_float("TPC_LLM_CRITIC_TEMPERATURE", 0.0)

    def critique(
        self,
        query: Mapping[str, Any],
        task: TaskIR,
        candidate_summaries: Sequence[Mapping[str, Any]],
        deterministic_failures: Sequence[Mapping[str, Any]],
        round_index: int,
    ) -> CriticReport:
        if not self.enabled:
            return CriticReport(status="disabled")
        if self.backbone_llm is None or _is_dummy_llm(self.backbone_llm):
            return CriticReport(status="skipped_or_empty", summary="No usable critic LLM configured.")

        payload = self._payload(
            query,
            task,
            candidate_summaries,
            deterministic_failures,
            round_index,
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "You are cosplaying the traveler/user who wrote the request, "
                    "but you are also a strict travel-plan critic. You are not "
                    "allowed to invent new POIs, restaurants, hotels, prices, IDs, "
                    "or routes. You are not allowed to output a final itinerary. "
                    "You may only critique candidate plans and request repair "
                    "actions using the exact JSON schema."
                ),
            },
            {
                "role": "user",
                "content": payload,
            },
        ]

        try:
            response = self.backbone_llm(messages, one_line=False, json_mode=True)
        except Exception as exc:
            return CriticReport(
                status="error",
                summary="{}: {}".format(type(exc).__name__, exc),
                raw_response=None,
            )

        if _looks_empty(response):
            return CriticReport(
                status="skipped_or_empty",
                summary="Critic returned an empty or placeholder response.",
                raw_response=response,
            )

        parsed = _loads_json_object(response)
        if not isinstance(parsed, Mapping):
            return CriticReport(
                status="parse_error",
                summary="Critic response was not a JSON object.",
                raw_response=response,
            )

        report = self._sanitize(parsed, query, task, candidate_summaries, deterministic_failures)
        report.raw_response = response
        return report

    def _payload(
        self,
        query: Mapping[str, Any],
        task: TaskIR,
        candidate_summaries: Sequence[Mapping[str, Any]],
        deterministic_failures: Sequence[Mapping[str, Any]],
        round_index: int,
    ) -> str:
        request = {
            "role": (
                "Critique the candidate plans. Do not write an itinerary. "
                "Return only JSON."
            ),
            "language": self.lang,
            "round_index": int(round_index),
            "temperature_hint": self.temperature,
            "natural_language_query": _natural_language(query, task),
            "parsed_task_summary": _task_summary(task),
            "deterministic_failure_summary": to_jsonable(deterministic_failures),
            "candidate_summaries": to_jsonable(candidate_summaries),
            "allowed_actions": sorted(ALLOWED_ACTIONS),
            "allowed_solver_hints": sorted(ALLOWED_SOLVER_HINTS),
            "output_schema": {
                "status": "ok",
                "summary": "...",
                "candidate_ranking": [
                    {"label": "...", "rank": 1, "reason": "..."}
                ],
                "intents": [
                    {
                        "action": "...",
                        "target_type": (
                            "attraction|restaurant|hotel|intercity|innercity|"
                            "time|budget|unknown"
                        ),
                        "target_name": "... or null",
                        "day": 1,
                        "slot": "lunch|dinner|attraction|hotel|return|unknown|null",
                        "reason": "...",
                        "solver_hint": "local|milp|either|none",
                        "priority": 1,
                        "confidence": 0.0,
                    }
                ],
                "warnings": [],
            },
            "rules": [
                "Only use target names already visible in the query or candidate summaries.",
                "If deterministic failures already identify the issue, confirm or prioritize them.",
                "Suggest at most 4 additional repair intents.",
                "Use priority 1 for the most important repair.",
                "Use uncertain when the evidence is weak.",
                "Prefer no_change when all deterministic failures are already acceptable.",
            ],
        }
        text = json.dumps(request, ensure_ascii=False, sort_keys=True)
        max_chars = max(2000, env_int("TPC_LLM_CRITIC_MAX_CHARS", 12000))
        if len(text) > max_chars:
            request["candidate_summaries"] = _truncate_jsonable(candidate_summaries, max_chars // 2)
            request["deterministic_failure_summary"] = _truncate_jsonable(
                deterministic_failures,
                max_chars // 3,
            )
            text = json.dumps(request, ensure_ascii=False, sort_keys=True)
        if len(text) > max_chars:
            text = text[: max_chars - 32] + "\n...[truncated]"
        return text

    def _sanitize(
        self,
        parsed: Mapping[str, Any],
        query: Mapping[str, Any],
        task: TaskIR,
        candidate_summaries: Sequence[Mapping[str, Any]],
        deterministic_failures: Sequence[Mapping[str, Any]],
    ) -> CriticReport:
        allowed_text = _allowed_reference_text(query, task, candidate_summaries, deterministic_failures)
        labels = {
            clean_text(item.get("label"))
            for item in candidate_summaries
            if isinstance(item, Mapping) and clean_text(item.get("label"))
        }
        warnings = []

        ranking = []
        for item in parsed.get("candidate_ranking") or []:
            if not isinstance(item, Mapping):
                continue
            label = clean_text(item.get("label"))
            if labels and label not in labels:
                warnings.append("dropped_unknown_candidate_ranking:{}".format(label))
                continue
            rank = _safe_int(item.get("rank"), 999)
            ranking.append(
                {
                    "label": label,
                    "rank": max(1, rank),
                    "reason": clean_text(item.get("reason"))[:400],
                }
            )
        ranking = sorted(ranking, key=lambda item: item["rank"])

        intents: List[RepairIntent] = []
        for raw_intent in parsed.get("intents") or []:
            if len(intents) >= 4:
                break
            if not isinstance(raw_intent, Mapping):
                continue
            action = normalize_token(raw_intent.get("action"))
            if action not in ALLOWED_ACTIONS:
                warnings.append("dropped_unknown_action:{}".format(clean_text(raw_intent.get("action"))))
                continue

            target_type = normalize_token(raw_intent.get("target_type")) or "unknown"
            if target_type not in ALLOWED_TARGET_TYPES:
                target_type = "unknown"

            solver_hint = normalize_token(raw_intent.get("solver_hint")) or "none"
            if solver_hint not in ALLOWED_SOLVER_HINTS:
                solver_hint = "none"

            slot = normalize_token(raw_intent.get("slot"))
            if slot in {"", "null", "none"}:
                slot = None
            elif slot not in ALLOWED_SLOTS:
                slot = "unknown"

            target_name = clean_text(raw_intent.get("target_name"))
            if target_name and not _name_allowed(target_name, allowed_text):
                warnings.append("dropped_unknown_target_name:{}".format(target_name[:80]))
                target_name = None

            priority = _safe_int(raw_intent.get("priority"), 3)
            confidence = _safe_float(raw_intent.get("confidence"), 0.0)

            intents.append(
                RepairIntent(
                    action=action,
                    target_type=target_type,
                    target_name=target_name or None,
                    day=_safe_optional_int(raw_intent.get("day")),
                    slot=slot,
                    reason=clean_text(raw_intent.get("reason"))[:600],
                    solver_hint=solver_hint,
                    priority=max(1, min(5, priority)),
                    confidence=max(0.0, min(1.0, confidence)),
                    source="llm",
                    raw=dict(raw_intent),
                )
            )

        intents.sort(key=lambda item: (item.priority, -item.confidence, item.action))

        for warning in parsed.get("warnings") or []:
            warning_text = clean_text(warning)
            if warning_text:
                warnings.append(warning_text[:400])

        status = normalize_token(parsed.get("status")) or "ok"
        if status not in {"ok", "skipped", "warning"}:
            status = "ok"
        return CriticReport(
            status=status,
            summary=clean_text(parsed.get("summary"))[:1000],
            intents=intents,
            candidate_ranking=ranking,
            warnings=warnings[:20],
            raw_response=parsed,
        )


def _natural_language(query: Mapping[str, Any], task: TaskIR) -> str:
    for key in ("nature_language", "natural_language", "query", "text", "prompt"):
        value = query.get(key) if isinstance(query, Mapping) else None
        if value:
            return clean_text(value)
    return clean_text(getattr(task, "nature_language", ""))


def _task_summary(task: TaskIR) -> Dict[str, Any]:
    return {
        "uid": task.uid,
        "days": task.days,
        "people_number": task.people_number,
        "start_city": task.start_city,
        "target_city": task.target_city,
        "constraints": [constraint.to_dict() for constraint in task.constraints],
        "or_groups": [group.to_dict() for group in task.or_groups],
    }


def _is_dummy_llm(backbone_llm: Any) -> bool:
    name = clean_text(getattr(backbone_llm, "name", ""))
    class_name = clean_text(getattr(getattr(backbone_llm, "__class__", None), "__name__", ""))
    return name in {"EmptyLLM", "TPCLLM"} or class_name in {"EmptyLLM", "TPCLLM"}


def _looks_empty(response: Any) -> bool:
    text = clean_text(response).casefold()
    return text in {
        "",
        "empty llm response",
        '{"error": "request failed, please try again."}',
    }


def _loads_json_object(response: Any) -> Optional[Mapping[str, Any]]:
    if isinstance(response, Mapping):
        return response
    text = clean_text(response)
    if not text:
        return None
    try:
        value = json.loads(text)
        return value if isinstance(value, Mapping) else None
    except Exception:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        try:
            value = json.loads(match.group(0))
            return value if isinstance(value, Mapping) else None
        except Exception:
            return None
    return None


def _allowed_reference_text(
    query: Mapping[str, Any],
    task: TaskIR,
    candidate_summaries: Sequence[Mapping[str, Any]],
    deterministic_failures: Sequence[Mapping[str, Any]],
) -> str:
    value = {
        "query": to_jsonable(query),
        "task": _task_summary(task),
        "candidate_summaries": to_jsonable(candidate_summaries),
        "deterministic_failures": to_jsonable(deterministic_failures),
    }
    return normalize_token(json.dumps(value, ensure_ascii=False, sort_keys=True))


def _name_allowed(name: str, allowed_text: str) -> bool:
    token = normalize_token(name)
    if not token:
        return True
    return token in allowed_text


def _truncate_jsonable(value: Any, max_chars: int) -> Any:
    text = json.dumps(to_jsonable(value), ensure_ascii=False, sort_keys=True)
    if len(text) <= max_chars:
        return to_jsonable(value)
    return text[: max(0, max_chars - 20)] + "...[truncated]"


def _safe_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_optional_int(value: Any) -> Optional[int]:
    if value in (None, "", "null", "none"):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _safe_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
