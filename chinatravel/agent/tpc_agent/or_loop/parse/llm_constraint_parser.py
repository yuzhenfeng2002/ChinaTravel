"""Optional caller-supplied LLM constraint parser."""

import json
import re
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from ..core.ir import ConstraintIR


def should_call_llm_parser(text: str, regex_constraints: Sequence[ConstraintIR]) -> bool:
    if not str(text or "").strip():
        return False
    if not regex_constraints:
        return True
    return any(item.kind == "unknown" for item in regex_constraints)


def build_messages(query: Mapping[str, Any], regex_constraints: Sequence[ConstraintIR]) -> List[Dict[str, str]]:
    text = str(query.get("nature_language") or query.get("query") or query.get("text") or "")
    return [
        {
            "role": "system",
            "content": "Extract ChinaTravel constraints as compact JSON. Do not invent entities.",
        },
        {
            "role": "user",
            "content": json.dumps(
                {
                    "query": text,
                    "known_constraints": [item.to_dict() for item in regex_constraints],
                    "schema": {"constraints": [{"kind": "string", "operator": "string", "value": "any"}]},
                },
                ensure_ascii=False,
            ),
        },
    ]


def parse_with_llm(
    query: Mapping[str, Any],
    backbone_llm: Any,
    regex_constraints: Sequence[ConstraintIR],
) -> Tuple[List[ConstraintIR], Dict[str, Any]]:
    metadata = {"called": False, "error": None, "raw_response": None}
    if backbone_llm is None:
        metadata["error"] = "no_backbone_llm"
        return [], metadata

    try:
        metadata["called"] = True
        response = backbone_llm(build_messages(query, regex_constraints), one_line=False, json_mode=True)
        metadata["raw_response"] = response
        payload = _json_object(response)
        constraints = [_constraint_from_item(item) for item in payload.get("constraints", []) if isinstance(item, Mapping)]
        return [item for item in constraints if item is not None], metadata
    except Exception as exc:
        metadata["error"] = "{}: {}".format(type(exc).__name__, exc)
        return [], metadata


def _json_object(response: Any) -> Dict[str, Any]:
    if isinstance(response, Mapping):
        return dict(response)
    text = str(response or "").strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except Exception:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if match:
            return json.loads(match.group(0))
    return {}


def _constraint_from_item(item: Mapping[str, Any]) -> ConstraintIR:
    value = item.get("value")
    if value is None and "values" in item:
        value = item.get("values")
    return ConstraintIR(
        kind=str(item.get("kind") or "unknown"),
        operator=str(item.get("operator") or "unknown"),
        value=value,
        text=str(item.get("text") or ""),
        raw_text=str(item.get("raw_text") or item.get("text") or ""),
        source="llm_constraint_parser",
        confidence=float(item.get("confidence") or 0.4),
        metadata={"llm_raw": dict(item)},
    )


__all__ = ["build_messages", "parse_with_llm", "should_call_llm_parser"]
