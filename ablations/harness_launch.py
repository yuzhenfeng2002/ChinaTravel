"""Run the LLM4OR4TPC harness unchanged, adding DeepSeek's thinking switch.

The harness's SGLang client asks for non-thinking output with an SGLang-only
field (chat_template_kwargs), which the DeepSeek API ignores; DeepSeek models
think by default. This launcher adds DeepSeek's own field,
{"thinking": {"type": DEEPSEEK_THINKING}}, to every request, then runs
agent_env/scripts/solve_script_with_harness.py with the same arguments.

  DEEPSEEK_THINKING=disabled  (default) matches the formal non-thinking profile
  DEEPSEEK_THINKING=enabled   lets the model think
  DEEPSEEK_THINKING=          sends nothing extra

Run from the root of a ChinaTravel checkout:
  python ablations/harness_launch.py --method full --query-dir ... --results-root ...
"""

import os
import runpy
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

harness = os.path.join(os.getcwd(), "agent_env", "scripts", "solve_script_with_harness.py")
sys.argv = [harness] + sys.argv[1:]
runpy.run_path(harness, run_name="__main__")
