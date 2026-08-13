from __future__ import annotations

import time
import unittest
from unittest.mock import patch

from chinatravel.agent.tpc_agent.or_loop.core.ir import CandidatePlan, LoopState, ScoreReport
from chinatravel.agent.tpc_agent.or_loop.loop.engine import _select_visible_environment_candidate
from chinatravel.agent.tpc_agent.or_loop.scoring.official_wrapper import evaluate_visible_environment


def _candidate(label: str, marker: str, score: float) -> CandidatePlan:
    report = ScoreReport(score_tuple=[score])
    return CandidatePlan(
        label=label,
        plan={"itinerary": [{"day": 1, "activities": []}], "marker": marker},
        score=report,
    )


class VisibleEnvironmentGateTests(unittest.TestCase):
    def test_visible_evaluator_strips_oracle_fields(self) -> None:
        captured = {}

        def fake_evaluate(query, plan, lang="en"):
            captured.update(query)
            return {"schema_ok": True, "commonsense_ok": True, "hard_logic_ok": True}

        query = {
            "uid": "q1",
            "start_city": "Nanjing",
            "target_city": "Guangzhou",
            "hard_logic": ["private"],
            "hard_logic.py": ["private"],
            "hard_logic_py": ["private"],
            "hard_logic_nl": ["private"],
        }
        with patch(
            "chinatravel.agent.tpc_agent.or_bridge.scoring.evaluate_one",
            side_effect=fake_evaluate,
        ):
            result = evaluate_visible_environment(query, {"itinerary": []})

        self.assertEqual(captured["uid"], "q1")
        self.assertFalse({"hard_logic", "hard_logic.py", "hard_logic_py", "hard_logic_nl"}.intersection(captured))
        self.assertIsNone(result["hard_logic_ok"])
        self.assertTrue(result["visible_environment_available"])

    def test_gate_recovers_best_passing_backup(self) -> None:
        incumbent = _candidate("higher_invalid", "bad", 2.0)
        backup = _candidate("lower_valid", "good", 1.0)
        state = LoopState(
            best_plan=incumbent,
            best_score=incumbent.score,
            candidate_plans=[backup, incumbent],
        )

        def fake_evaluator(query, plan, lang="en"):
            passed = plan.get("marker") == "good"
            return {
                "schema_ok": True,
                "commonsense_ok": passed,
                "error_summary": [] if passed else ["environment_failure"],
            }

        result = _select_visible_environment_candidate(
            {"uid": "q1"},
            state,
            lang="en",
            deadline=time.time() + 5.0,
            evaluator=fake_evaluator,
        )

        self.assertEqual(result["status"], "passed")
        self.assertTrue(result["recovered"])
        self.assertIs(state.best_plan, backup)
        self.assertIs(state.best_score, backup.score)

    def test_gate_keeps_passing_incumbent(self) -> None:
        incumbent = _candidate("valid", "good", 2.0)
        state = LoopState(
            best_plan=incumbent,
            best_score=incumbent.score,
            candidate_plans=[incumbent],
        )

        result = _select_visible_environment_candidate(
            {"uid": "q1"},
            state,
            lang="en",
            deadline=time.time() + 5.0,
            evaluator=lambda query, plan, lang="en": {
                "schema_ok": True,
                "commonsense_ok": True,
            },
        )

        self.assertEqual(result["status"], "passed")
        self.assertFalse(result["recovered"])
        self.assertEqual(len(result["checked"]), 1)
        self.assertIs(state.best_plan, incumbent)


if __name__ == "__main__":
    unittest.main()
