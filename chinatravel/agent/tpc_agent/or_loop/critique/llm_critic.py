"""Optional LLM critic facade."""

import os
from typing import Any, Dict, Mapping, Sequence

from .prompts import build_critic_messages
from .sanitize import collect_allowed_names, parse_json_object, sanitize_intents


class LLMCritic:
    def __init__(self, backbone_llm: Any = None, enabled: bool = False):
        self.backbone_llm = backbone_llm
        self.enabled = bool(enabled)

    def critique(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        if not self.enabled:
            return {"status": "skipped", "summary": "LLM critic disabled.", "intents": [], "warnings": []}
        if self.backbone_llm is None or _is_dummy_llm(self.backbone_llm):
            return {"status": "skipped", "summary": "No usable critic LLM configured.", "intents": [], "warnings": []}
        try:
            messages = build_critic_messages(payload)
            response = self.backbone_llm(messages, one_line=False, json_mode=True)
            parsed = parse_json_object(response)
            allowed_names = collect_allowed_names(
                payload.get("natural_language_query"),
                payload.get("parsed_task"),
                payload.get("best_candidate_summary"),
                payload.get("top_candidate_summaries"),
                payload.get("candidate_pool_summary"),
            )
            intents = sanitize_intents(parsed, allowed_names=allowed_names, max_intents=4)
            report = {
                "status": parsed.get("status") or "ok",
                "summary": parsed.get("summary") or "",
                "diagnosis": parsed.get("diagnosis") or "",
                "root_cause": parsed.get("root_cause") or "",
                "tool_gap": dict(parsed.get("tool_gap") or {}),
                "intents": [intent.to_dict() for intent in intents],
                "warnings": list(parsed.get("warnings") or []),
                "raw_response": response,
            }
            if _trace_enabled():
                report.update(
                    {
                        "prompt_messages": messages,
                        "parsed_response": parsed,
                        "sanitized_intents": [intent.to_dict() for intent in intents],
                    }
                )
            return report
        except Exception as exc:
            return {"status": "warning", "summary": "LLM critic error.", "intents": [], "warnings": ["{}: {}".format(type(exc).__name__, exc)]}


def _is_dummy_llm(backbone_llm: Any) -> bool:
    name = str(getattr(backbone_llm, "name", "") or "")
    class_name = str(getattr(getattr(backbone_llm, "__class__", None), "__name__", "") or "")
    return name in {"EmptyLLM", "TPCLLM"} or class_name in {"EmptyLLM", "TPCLLM"}


def _trace_enabled() -> bool:
    return str(os.environ.get("TPC_V2_TRACE_LLM_SUPERVISION", "")).strip().casefold() in {"1", "true", "yes", "y", "on"}


__all__ = ["LLMCritic"]
