from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import time
import unittest
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "agent_env" / "scripts" / "solve_script_with_harness.py"
SPEC = importlib.util.spec_from_file_location("phase2_harness", SCRIPT)
assert SPEC and SPEC.loader
HARNESS = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = HARNESS
SPEC.loader.exec_module(HARNESS)


def _query(uid: str) -> dict:
    return {
        "uid": uid,
        "start_city": "Nanjing",
        "target_city": "Guangzhou",
        "days": 2,
        "people_number": 2,
        "nature_language": "Two people travel for two days.",
        "hard_logic.py": ["result=True"],
        "hard_logic_py": ["result=True"],
    }


class _FastAgent:
    def run(self, query, prob_idx, oralce_translation=False):
        return True, {"uid": prob_idx, "query": dict(query)}


class _SlowAgent:
    def run(self, query, prob_idx, oralce_translation=False):
        time.sleep(10)
        return True, {}


class Phase2HarnessTests(unittest.TestCase):
    def test_model_environment_overrides_toml_defaults(self) -> None:
        variables = {
            "TPC_LLM_BASE_URL": "http://127.0.0.1:39999/v1",
            "TPC_LLM_MODEL": "served-model",
            "TPC_LLM_API_KEY": "test-key",
            "TPC_LLM_TIMEOUT": "7.5",
            "TPC_LLM_MAX_RETRIES": "3",
            "TPC_LLM_MAX_TOKENS": "777",
        }
        config = {
            "base_url": "http://wrong:30000/v1",
            "model": "wrong-model",
            "api_key": "wrong-key",
            "timeout_seconds": 45,
            "max_retries": 1,
            "max_tokens": 2048,
        }
        with patch.dict(os.environ, variables, clear=False):
            llm = HARNESS.build_llm(config)
        self.assertEqual(llm.base_url, variables["TPC_LLM_BASE_URL"])
        self.assertEqual(llm.model, variables["TPC_LLM_MODEL"])
        self.assertEqual(llm.api_key, variables["TPC_LLM_API_KEY"])
        self.assertEqual(llm.timeout, 7.5)
        self.assertEqual(llm.max_retries, 3)
        self.assertEqual(llm.max_tokens, 777)

    def test_planner_environment_overrides_config_except_oracle_evaluator(self) -> None:
        with patch.dict(
            os.environ,
            {"TPC_V2_USE_DP": "0", "TPC_V2_USE_OFFICIAL_EVAL": "1"},
            clear=False,
        ):
            HARNESS.configure_planner(
                {"TPC_V2_USE_DP": True, "TPC_V2_USE_OFFICIAL_EVAL": True}
            )
            self.assertEqual(os.environ["TPC_V2_USE_DP"], "0")
            self.assertEqual(os.environ["TPC_V2_USE_OFFICIAL_EVAL"], "0")

    def test_planner_config_overrides_packaged_defaults(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            HARNESS.configure_planner({"TPC_V2_ENABLE_LLM_CRITIC": True})
            self.assertEqual(os.environ["TPC_V2_ENABLE_LLM_CRITIC"], "1")

    def test_formal_profile_enables_all_bounded_llm_stages_without_milp(self) -> None:
        self.assertEqual(HARNESS.DEFAULT_PLANNER_ENV["TPC_ENABLE_REFINEMENT"], "1")
        for name in (
            "TPC_ENABLE_LLM_CRITIC",
            "TPC_V2_ENABLE_LLM_CRITIC",
            "TPC_V2_ENABLE_LLM_DIRECTOR",
            "TPC_V2_ENABLE_LLM_PARSER_AUDIT",
            "TPC_V2_QUALITY_USE_LLM_DIRECTOR",
        ):
            self.assertEqual(HARNESS.DEFAULT_PLANNER_ENV[name], "1")
        for name in (
            "TPC_USE_GUROBI",
            "TPC_V2_USE_GUROBI",
            "TPC_V2_USE_ROUTE_MILP",
            "TPC_V2_ENABLE_MILP_TOOL",
            "TPC_V2_QUALITY_USE_MILP",
        ):
            self.assertEqual(HARNESS.DEFAULT_PLANNER_ENV[name], "0")
        self.assertEqual(HARNESS.DEFAULT_PLANNER_ENV["TPC_V2_ENABLE_VISIBLE_ENV_GATE"], "1")
        model = HARNESS.section(HARNESS.read_config(HARNESS.DEFAULT_CONFIG), "model")
        self.assertEqual(model["timeout_seconds"], 15)
        self.assertEqual(model["max_retries"], 0)
        self.assertEqual(model["max_tokens"], 768)

    def test_host_environment_cannot_reactivate_milp(self) -> None:
        names = (
            "TPC_USE_GUROBI",
            "TPC_V2_USE_GUROBI",
            "TPC_V2_USE_ROUTE_MILP",
            "TPC_V2_ENABLE_MILP_TOOL",
            "TPC_V2_QUALITY_USE_MILP",
        )
        with patch.dict(os.environ, {name: "1" for name in names}, clear=False):
            HARNESS.configure_planner({name: True for name in names})
            for name in names:
                self.assertEqual(os.environ[name], "0")

    @unittest.skipUnless(hasattr(HARNESS.signal, "SIGALRM"), "POSIX alarm required")
    def test_wall_timeout_repeats_if_inner_code_swallows_first_alarm(self) -> None:
        with self.assertRaises(HARNESS.QueryTimedOut):
            with HARNESS.wall_timeout(0.1):
                try:
                    time.sleep(0.3)
                except HARNESS.QueryTimedOut:
                    pass
                time.sleep(0.3)

    @unittest.skipUnless(
        "fork" in HARNESS.multiprocessing.get_all_start_methods(),
        "fork process supervision required",
    )
    def test_process_supervisor_returns_successful_result(self) -> None:
        success, value = HARNESS.run_agent_with_timeout(
            _FastAgent(), _query("q1"), "q1", wall_seconds=2.0
        )
        self.assertTrue(success)
        self.assertEqual(value["uid"], "q1")

    @unittest.skipUnless(
        "fork" in HARNESS.multiprocessing.get_all_start_methods(),
        "fork process supervision required",
    )
    def test_process_supervisor_terminates_stuck_agent(self) -> None:
        started = time.monotonic()
        with self.assertRaises(HARNESS.QueryTimedOut):
            HARNESS.run_agent_with_timeout(
                _SlowAgent(), _query("q1"), "q1", wall_seconds=0.2
            )
        self.assertLess(time.monotonic() - started, 2.0)

    def test_official_oracle_evaluator_is_disabled(self) -> None:
        self.assertEqual(HARNESS.DEFAULT_PLANNER_ENV["TPC_V2_USE_OFFICIAL_EVAL"], "0")

    def test_visible_query_hides_all_oracle_fields(self) -> None:
        query = _query("q1")
        query["hard_logic"] = ["private"]
        query["hard_logic_nl"] = ["private"]
        visible = HARNESS.visible_query(query)
        self.assertFalse(HARNESS.ORACLE_KEYS.intersection(visible))
        self.assertEqual(visible["uid"], "q1")

    def test_formal_cli_arguments_are_accepted(self) -> None:
        with patch.object(
            sys,
            "argv",
            [
                str(SCRIPT),
                "--method",
                "formal-method",
                "--split",
                "private-split",
            ],
        ):
            args = HARNESS.parse_args()
        self.assertEqual(args.method, "formal-method")
        self.assertEqual(args.split, "private-split")

    def test_query_directory_loads_only_query_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index in range(3):
                (root / f"q{index}.json").write_text(
                    json.dumps(_query(f"q{index}")), encoding="utf-8"
                )
            (root / "not-a-query.json").write_text('{"data": []}', encoding="utf-8")
            source = HARNESS.load_query_directory(root)
        self.assertEqual([query["uid"] for query in source.queries], ["q0", "q1", "q2"])

    def test_directory_discovery_accepts_an_arbitrary_query_count(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index in range(3):
                (root / "q{}.json".format(index)).write_text(
                    json.dumps(_query("q{}".format(index))), encoding="utf-8"
                )
            sources = HARNESS.discover_query_directories(root)
        self.assertEqual(len(sources), 1)
        self.assertEqual(len(sources[0].queries), 3)

    def test_split_loader_requests_public_fields_only(self) -> None:
        query_data = {
            "q1": _query("q1"),
            "q2": _query("q2"),
        }
        with patch(
            "chinatravel.data.load_datasets.load_query",
            return_value=(["q1", "q2"], query_data),
        ) as loader:
            source = HARNESS.load_split("private-split", "en")
        loader_args = loader.call_args.args[0]
        self.assertFalse(loader_args.oracle_translation)
        self.assertEqual(loader_args.splits, "private-split")
        self.assertEqual(len(source.queries), 2)
        for query in source.queries:
            self.assertFalse(HARNESS.ORACLE_KEYS.intersection(query))

    def test_split_loader_reads_no_dsl_fixture_with_dynamic_size(self) -> None:
        from chinatravel.data import load_datasets

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            split_root = root / "chinatravel" / "evaluation" / "default_splits"
            query_root = root / "chinatravel" / "data" / "en" / "private-split"
            split_root.mkdir(parents=True)
            query_root.mkdir(parents=True)
            ids = ["q1", "q2", "q3"]
            (split_root / "private-split.txt").write_text(
                "\n".join(ids) + "\n", encoding="utf-8"
            )
            for uid in ids:
                query = HARNESS.visible_query(_query(uid))
                (query_root / "{}.json".format(uid)).write_text(
                    json.dumps(query), encoding="utf-8"
                )
            with patch.object(load_datasets, "project_root_path", str(root)):
                source = HARNESS.load_split("private-split", "en")
        self.assertEqual([query["uid"] for query in source.queries], ids)
        self.assertTrue(all(not HARNESS.ORACLE_KEYS.intersection(q) for q in source.queries))

    def test_formal_command_uses_split_and_method_without_count_assumption(self) -> None:
        queries = [_query("q1"), _query("q2")]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "config.toml"
            config_path.write_text(
                "[run]\n"
                "lang = \"en\"\n"
                "split = \"wrong-config-split\"\n"
                "method = \"wrong-config-method\"\n"
                "log_dir = {!r}\n"
                "shutdown_buffer_seconds = 15\n".format(str(root / "logs")),
                encoding="utf-8",
            )
            args = Namespace(
                config=str(config_path),
                query_dir=None,
                split="private-split",
                method="formal-method",
                results_root=str(root / "results"),
                limit=None,
                per_query_timeout=10.0,
                global_timeout=60.0,
                resume=False,
                no_llm=True,
            )
            source = HARNESS.QuerySource("split:private-split", queries)
            agent = SimpleNamespace(total_time_limit=10.0)
            with patch.dict(
                os.environ,
                {
                    "TPC_SPLIT": "wrong-env-split",
                    "TPC_QUERY_DIR": "/wrong/env/query-dir",
                },
            ), patch.object(
                HARNESS, "parse_args", return_value=args
            ), patch.object(
                HARNESS, "select_query_source", return_value=source
            ) as selector, patch.object(
                HARNESS, "build_agent", return_value=agent
            ), patch.object(
                HARNESS,
                "run_agent_with_timeout",
                side_effect=lambda _agent, query, _uid, wall_seconds: (
                    True,
                    HARNESS.minimal_plan(query),
                ),
            ):
                self.assertEqual(HARNESS.main(), 0)
            selector.assert_called_once_with(
                query_dir="", split="private-split", lang="en"
            )
            self.assertTrue((root / "results" / "formal-method" / "q1.json").is_file())
            self.assertTrue((root / "results" / "formal-method" / "q2.json").is_file())

    def test_discovery_penalizes_familiar_and_phase1_sources(self) -> None:
        self.assertGreater(HARNESS.source_score("phase2_final_heldout"), 0)
        self.assertLess(HARNESS.source_score("phase2_familiar"), 0)
        self.assertLess(HARNESS.source_score("TPC_IJCAI_2026_phase1"), 0)

    def test_minimal_fallback_is_structurally_valid(self) -> None:
        plan = HARNESS.minimal_plan(_query("q1"))
        self.assertTrue(HARNESS._structurally_valid_plan(plan))
        self.assertEqual(len(plan["itinerary"]), 2)

    def test_resume_rejects_corrupt_or_invalid_existing_result(self) -> None:
        schema = HARNESS.load_output_schema()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "result.json"
            path.write_text("not json", encoding="utf-8")
            self.assertFalse(HARNESS.valid_existing_result(path, schema))
            path.write_text('{"itinerary": []}', encoding="utf-8")
            self.assertFalse(HARNESS.valid_existing_result(path, schema))
            path.write_text(
                json.dumps(HARNESS.minimal_plan(_query("q1"))),
                encoding="utf-8",
            )
            self.assertTrue(HARNESS.valid_existing_result(path, schema))


if __name__ == "__main__":
    unittest.main()
