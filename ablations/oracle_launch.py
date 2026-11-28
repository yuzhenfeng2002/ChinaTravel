"""Upper-bound run: the LLM4OR4TPC harness with perfect understanding of the request.

Runs agent_env/scripts/solve_script_with_harness.py unchanged except for two
switches the formal Phase 2 profile turns off:
  1. the planner receives the official ground-truth constraints (hard_logic_py),
     so the engine compiles them instead of parsing the natural language;
  2. the planner's own scorer uses the official evaluator (TPC_V2_USE_OFFICIAL_EVAL=1),
     so every candidate and repair is judged by the exact official checks.
Everything else (DP/MILP off, time limits, LLM limits) stays as in the formal profile.
DeepSeek's thinking switch is added to LLM requests as in harness_launch.py.

This is NOT a valid competition setting (it reads the answer key); it measures how
far search and repair can go when understanding is perfect.

Run from the root of a ChinaTravel checkout:
  python ablations/oracle_launch.py --method oracle_full_all --query-dir ... --results-root ...
"""

import importlib.util
import os
import sys

sys.path.insert(0, os.getcwd())

thinking = os.environ.get("DEEPSEEK_THINKING", "disabled").strip()
if thinking:
    from chinatravel.agent.tpc_agent import tpc_llm

    original_post_json = tpc_llm.SGLangLLM._post_json

    def _post_json_with_thinking(self, path, payload):
        payload = dict(payload)
        if path.endswith("/chat/completions"):
            payload.setdefault("thinking", {"type": thinking})
        return original_post_json(self, path, payload)

    tpc_llm.SGLangLLM._post_json = _post_json_with_thinking

harness_path = os.path.join(os.getcwd(), "agent_env", "scripts", "solve_script_with_harness.py")
spec = importlib.util.spec_from_file_location("llm4or4tpc_harness", harness_path)
harness = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = harness  # dataclasses in the harness need the module registered
spec.loader.exec_module(harness)

# 1. Keep the ground-truth fields when handing each query to the planner.
harness.visible_query = lambda query: dict(query)

# 2. Let the planner's scorer use the official evaluator (the formal profile forces it off).
original_configure_planner = harness.configure_planner


def configure_planner_with_official_eval(config, no_llm=False):
    original_configure_planner(config, no_llm=no_llm)
    os.environ["TPC_V2_USE_OFFICIAL_EVAL"] = "1"


harness.configure_planner = configure_planner_with_official_eval

sys.argv = [harness_path] + sys.argv[1:]
sys.exit(harness.main())
