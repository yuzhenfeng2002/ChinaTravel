"""Lazy official evaluator wrapper for V2."""

import json
from pathlib import Path
from typing import Any, Dict, Mapping


ORACLE_KEYS = {"hard_logic", "hard_logic.py", "hard_logic_py", "hard_logic_nl"}


def evaluate_official(query: Any, plan: Any, lang: str = "en") -> Dict[str, Any]:
    """Evaluate one plan with the current official wrappers.

    This function never raises. The heavy evaluator modules are imported lazily
    through the legacy OR bridge scoring wrapper.
    """

    try:
        from ...or_bridge.scoring import evaluate_one

        result = evaluate_one(hydrate_official_query(query, lang=lang), plan, lang=lang)
        result.setdefault("official_available", True)
        return result
    except Exception as exc:
        return {
            "schema_ok": None,
            "commonsense_ok": None,
            "hard_logic_ok": None,
            "official_available": False,
            "error_summary": [
                {
                    "stage": "official_wrapper",
                    "type": type(exc).__name__,
                    "message": str(exc),
                }
            ],
        }


def evaluate_visible_environment(query: Any, plan: Any, lang: str = "en") -> Dict[str, Any]:
    """Run only schema and commonsense checks using public query fields.

    Unlike :func:`evaluate_official`, this check never hydrates or evaluates
    hard-logic/oracle data.  It is therefore safe to use as a final Phase 2
    output gate on held-out queries.
    """

    public_query = (
        {key: value for key, value in query.items() if key not in ORACLE_KEYS}
        if isinstance(query, Mapping)
        else query
    )
    try:
        from ...or_bridge.scoring import evaluate_one

        result = evaluate_one(public_query, plan, lang=lang)
        # Defensive normalization: this gate must never report or depend on a
        # hard-logic result, even if a future evaluator infers one elsewhere.
        result["hard_logic_ok"] = None
        result["visible_environment_available"] = True
        return result
    except Exception as exc:
        return {
            "schema_ok": None,
            "commonsense_ok": None,
            "hard_logic_ok": None,
            "visible_environment_available": False,
            "error_summary": [
                {
                    "stage": "visible_environment_wrapper",
                    "type": type(exc).__name__,
                    "message": str(exc),
                }
            ],
        }


def hydrate_official_query(query: Any, lang: str = "en") -> Any:
    if not isinstance(query, dict):
        return query
    if query.get("hard_logic_py") or query.get("hard_logic"):
        return query
    uid = str(query.get("uid") or query.get("id") or query.get("query_id") or query.get("prob_idx") or "").strip()
    if not uid:
        return query
    oracle = _load_oracle_query(uid, lang)
    if not oracle:
        return query
    hydrated = dict(query)
    for key in ("hard_logic", "hard_logic.py", "hard_logic_py", "hard_logic_nl"):
        if key in oracle and key not in hydrated:
            hydrated[key] = oracle[key]
    return hydrated


def _load_oracle_query(uid: str, lang: str) -> Dict[str, Any]:
    root = Path(__file__).resolve().parents[5]
    candidates = []
    if str(lang or "").casefold() == "en":
        candidates.append(root / "chinatravel" / "environment" / "TPC_IJCAI_2026_phase1_EN" / "{}.json".format(uid))
    candidates.append(root / "chinatravel" / "environment" / "TPC_IJCAI_2026_phase1" / "{}.json".format(uid))
    candidates.append(root / "chinatravel" / "environment" / "TPC_IJCAI_2026_phase1_EN" / "{}.json".format(uid))
    for path in candidates:
        try:
            if path.exists():
                return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
    return {}


class OfficialEvaluator:
    def __init__(self, lang: str = "en"):
        self.lang = lang

    def evaluate(self, query: Any, plan: Any) -> Dict[str, Any]:
        return evaluate_official(query, plan, self.lang)


__all__ = [
    "OfficialEvaluator",
    "evaluate_official",
    "evaluate_visible_environment",
    "hydrate_official_query",
]
