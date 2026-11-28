"""Run one of the ChinaTravel repo's own agents as a comparison baseline.

Runs an agent from chinatravel/agent/load_model.py on a folder of query JSONs,
with the same treatment as the LLM4OR4TPC harness:
  * oracle / ground-truth fields are removed before the agent sees a query
    (no --oracle_translation), so baselines get only the natural-language input;
  * each query runs in a forked child that is killed after --timeout seconds;
  * plans go to <results-root>/<method>/<uid>.json and a harness-style
    run_summary.json goes to <logs-root>/<method>/, so score_ablation.py can
    score baselines and LLM4OR4TPC configurations side by side.

Agent calls mirror run_exp.py / run_tpc.py. Run from a ChinaTravel checkout:
  python ablations/run_baseline.py --agent ReAct --llm deepseek \
      --query-dir ablations/queries_all --results-root ablations/results_all \
      --logs-root agent_env/phase2_logs --method ReAct_all --timeout 180
"""

import argparse
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

# Fields the agents must not see (ground truth and release metadata).
HIDDEN_FIELDS = {
    "hard_logic", "hard_logic.py", "hard_logic_py", "hard_logic_nl",
    "constraint_keys", "tag", "official_phase2_evaluation",
}
# Agents that can plan from the natural-language request alone, in English.
# Not offered: UrbanTrip (TPC 2025 DSL-track solution; its NL->DSL step is
# disabled, so it reads the ground-truth hard_logic_py), LLM-modulo (run_exp.py
# requires oracle translation), RuleNeSy (needs oracle DSL), and Act / ReAct0
# (Chinese-only prompts).
SUPPORTED = ["ReAct", "LLMNeSy"]


def visible(query):
    return {k: v for k, v in query.items() if k not in HIDDEN_FIELDS}


def solve(agent_name, agent, query, uid):
    """Call the agent exactly as run_exp.py / run_tpc.py do."""
    if agent_name == "ReAct":
        plan_log = agent(query["nature_language"])
        plan = plan_log["ans"]
        if isinstance(plan, str):
            try:
                plan = json.loads(plan)
            except Exception:
                plan = {"plan": plan}
        return 1, plan
    if agent_name == "LLMNeSy":
        return agent.run(query, load_cache=True, oralce_translation=False, preference_search=False)
    raise ValueError("unsupported agent {}".format(agent_name))


def _child(sender, agent_name, agent, query, uid):
    try:
        success, plan = solve(agent_name, agent, query, uid)
        sender.send({"ok": True, "success": bool(success), "plan": plan})
    except BaseException as exc:  # report, never hang the parent
        try:
            sender.send({"ok": False, "error": "{}: {}".format(type(exc).__name__, exc)})
        except Exception:
            pass
    finally:
        sender.close()


def run_with_timeout(agent_name, agent, query, uid, seconds):
    ctx = multiprocessing.get_context("fork")
    receiver, sender = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child, args=(sender, agent_name, agent, query, uid), daemon=True)
    proc.start()
    sender.close()
    payload = None
    if receiver.poll(seconds):
        try:
            payload = receiver.recv()
        except EOFError:
            payload = None
    receiver.close()
    if proc.is_alive():
        proc.kill()
    proc.join(timeout=2)
    if payload is None:
        return "timeout" if proc.exitcode in (None, -9) else "crashed", {"error": "no result"}
    if not payload.get("ok"):
        return "exception", {"error": payload.get("error")}
    plan = payload.get("plan")
    if not isinstance(plan, dict):
        plan = {"error": "non-dict plan", "plan": plan}
    return ("ok" if payload.get("success") else "agent_unsuccessful"), plan


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--agent", required=True, choices=SUPPORTED)
    parser.add_argument("--llm", default="deepseek", help="model alias, e.g. deepseek or deepseek/<model>")
    parser.add_argument("--query-dir", required=True)
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--logs-root", default="agent_env/phase2_logs")
    parser.add_argument("--method", required=True)
    parser.add_argument("--timeout", type=float, default=180.0, help="seconds per query")
    parser.add_argument("--lang", default="en", choices=["en", "zh"])
    parser.add_argument("--thinking", default=os.environ.get("DEEPSEEK_THINKING", "disabled"),
                        help="DeepSeek thinking switch: disabled (default), enabled, or empty to send nothing")
    args = parser.parse_args()

    project_root = os.getcwd()
    sys.path.insert(0, project_root)
    from chinatravel.agent.load_model import create_agent_runtime

    # DeepSeek models think by default; send DeepSeek's own switch so baselines
    # use the same mode as the LLM4OR4TPC runs (see harness_launch.py).
    if args.thinking:
        from chinatravel.agent import llms

        original_request_args = llms.OpenAICompatibleLLM._request_args

        def _request_args_with_thinking(self, *a, **k):
            request_args = original_request_args(self, *a, **k)
            extra = dict(request_args.get("extra_body") or {})
            extra.setdefault("thinking", {"type": args.thinking})
            request_args["extra_body"] = extra
            return request_args

        llms.OpenAICompatibleLLM._request_args = _request_args_with_thinking

    llm = args.llm
    runtime = create_agent_runtime(
        args.agent, llm, project_root_path=project_root, lang=args.lang,
        oracle_translation=False, refine_steps=10, debug=False,
    )
    agent = runtime.agent

    queries = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(args.query_dir).glob("*.json"))]
    out_dir = Path(args.results_root) / args.method
    log_dir = Path(args.logs_root) / args.method
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    rows, started = [], time.monotonic()
    for i, full in enumerate(queries, start=1):
        uid = str(full["uid"])
        t0 = time.monotonic()
        status, plan = run_with_timeout(args.agent, agent, visible(full), uid, args.timeout)
        elapsed = time.monotonic() - t0
        tmp = out_dir / (uid + ".json.tmp")
        tmp.write_text(json.dumps(plan, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        os.replace(tmp, out_dir / (uid + ".json"))
        rows.append({"uid": uid, "status": status, "elapsed_seconds": round(elapsed, 3)})
        print("[{}/{}] {} uid={} status={} elapsed={:.1f}s".format(
            i, len(queries), args.method, uid, status, elapsed), flush=True)
        summary = {
            "method": args.method, "agent": args.agent, "llm": llm,
            "timeout_seconds": args.timeout,
            "fallback_count": sum(r["status"] != "ok" for r in rows),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "rows": rows,
        }
        (log_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Completed {} queries; non-ok: {}".format(len(rows), sum(r["status"] != "ok" for r in rows)))


if __name__ == "__main__":
    main()
