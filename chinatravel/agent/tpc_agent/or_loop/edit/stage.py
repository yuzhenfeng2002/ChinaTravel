"""LLM edit stage.

Runs after the existing planner has produced its final plan.  Each round the
LLM sees the request, the plan with ids, the result of its previous round and
candidate places, and sends a list of add/delete/modify/query operations, with
optional locks.  The operations are applied atomically to a copy, the
compute-only finisher recomputes transports/times/costs, and the candidate is
accepted only if

  1. it passes the official schema and common-sense checks (public, no answer key),
  2. every lock holds, and
  3. the planner's own parsed-constraint failures do not increase.

Quality metrics may go down; requirements come first.  Nothing runs after this
stage, so accepted edits and their locks are final.
"""

from __future__ import annotations

import contextlib
import io
import time
from typing import Any, Dict, List, Mapping, Optional

from ..core.ir import CandidatePlan
from ..critique.sanitize import parse_json_object
from ..scoring.deterministic_scorer import _heuristic_logic_failure_count
from ..scoring.official_wrapper import ORACLE_KEYS, evaluate_visible_environment
from ..tools.base import ToolContext
from .catalog import Catalog
from .finisher import Finisher
from .plan_ops import EditPlan, Locks, apply_ops, check_locks, kind_of, norm, render_plan

SYSTEM_PROMPT = """You edit an existing multi-day travel itinerary so that it satisfies every requirement in the traveler's request.
You do not rewrite the itinerary. You send edit operations; a program applies them, recomputes every in-city trip, time and cost from the travel database, and reports back.

How the program works:
- Activities keep the day and the order you give them. Each one starts as early as possible after you arrive there, but not before its requested start time and not outside opening hours.
- Meals must start before these times: breakfast 09:00, lunch 14:00 (and not before 11:00), dinner 20:00 (and not before 17:00). At most one breakfast, one lunch and one dinner per day.
- Attractions and restaurants must not repeat anywhere in the trip. Every day except the last ends at a hotel. The arrival (first activity of day 1) and the departure (last activity of the last day) are fixed.
- If your operations together cannot be scheduled, the program keeps, in order, those that can and drops the rest, telling you why. The result is accepted only if the whole plan still passes these rules, every lock holds, and the planner's own checks do not get worse; otherwise nothing from that round is applied and you are told why.
- Costs in the plan are totals for the whole group. Use only place names that appear in the plan, in the candidate lists or in query results, spelled exactly.

Operations. Ids such as "D2.3" refer to the plan exactly as shown in this message (they do not shift while your operations run):
{"op":"insert","kind":"attraction|breakfast|lunch|dinner|accommodation","name":"<exact name>","day":2,"after":"D2.3","start":"14:00","end":"15:30","mode":"metro","lock":["time"]}
  Give "after" or "before" (an id on that day) or "start"; otherwise the activity goes last before the hotel. "start", "end", "mode" and "lock" are optional.
{"op":"delete","id":"D2.3"}
{"op":"move","id":"D1.4","day":2,"after":"D2.2","lock":["day"]}
{"op":"set_time","id":"D2.3","start":"14:00","end":"15:00","lock":["time"]}
{"op":"replace","id":"D2.3","name":"<exact name of the same kind>"}
{"op":"set_mode","id":"D2.3","mode":"taxi|metro|walk","lock":["mode"]}   (the trip that arrives at D2.3)
{"op":"lock","id":"D2.3","fields":["keep","day","time","mode"]}   {"op":"unlock","id":"D2.3","fields":["time"]}
{"op":"order","before":"D1.2","after":"D2.3"}   (D1.2 must stay before D2.3)
{"op":"query","kind":"attraction|restaurant|hotel","name":"...","category":"...","max_price":100,"open_at":"19:00","near":"<place name>"}   (results are shown next round)
Lock what a requirement depends on, so that later edits cannot undo it.

Reply with one JSON object:
{"requirements":[{"text":"<short paraphrase of one requirement>","met":true,"why":"<what in the plan shows it>"}],
 "ops":[ ... ],
 "done":false}
List every requirement in the request and check it against the plan as shown. Give operations only for requirements that are not met, and do not disturb what already works. Set "done" to true when every requirement is met or nothing more can be done."""

_LOGIC_CATEGORIES = {"hard_logic", "budget", "entity", "time_window", "candidate", "transport"}


def _is_usable_llm(llm: Any) -> bool:
    if llm is None:
        return False
    name = type(llm).__name__.casefold()
    return "dummy" not in name and callable(llm)


def _public(query: Mapping[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in dict(query or {}).items() if key not in ORACLE_KEYS}


def commonsense_messages(query: Mapping[str, Any], plan: Mapping[str, Any], lang: str, limit: int = 6) -> List[str]:
    try:
        from chinatravel.symbol_verification import commonsense_constraint as cc
    except Exception as exc:  # pragma: no cover
        return ["common-sense checker unavailable: {}".format(exc)]
    functions = [cc.Is_activity_grounded, cc.Is_intercity_transport_correct, cc.Is_attractions_correct, cc.Is_hotels_correct,
                 cc.Is_restaurants_correct, cc.Is_transport_correct, cc.Is_time_correct, cc.Is_space_correct]
    messages: List[str] = []
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        try:
            cc._set_tool_lang(lang)
        except Exception:
            pass
        for function in functions:
            try:
                table, errors = function(dict(query), dict(plan), verbose=False)
                if table.iloc[0].sum() > 0:
                    messages.extend(str(item)[:240] for item in errors or [function.__name__])
            except Exception as exc:
                messages.append("{}: {}".format(function.__name__, exc)[:240])
    return messages[:limit]


class _Evaluator:
    def __init__(self, raw_query: Mapping[str, Any], task: Any, pool: Any, scorer: Any, lang: str):
        self.query = _public(raw_query)
        self.task = task
        self.pool = pool
        self.scorer = scorer
        self.lang = lang

    def __call__(self, plan: Mapping[str, Any]) -> Dict[str, Any]:
        visible = evaluate_visible_environment(self.query, plan, lang=self.lang)
        result: Dict[str, Any] = {
            "schema_ok": bool(visible.get("schema_ok")),
            "commonsense_ok": bool(visible.get("commonsense_ok")),
            "commonsense_errors": [],
            "planner_failures": None,
            "planner_issues": [],
        }
        if not result["commonsense_ok"]:
            result["commonsense_errors"] = commonsense_messages(self.query, plan, self.lang)
        try:
            report = self.scorer.score(self.query, self.task, self.pool, CandidatePlan(label="llm_edit_probe", plan=dict(plan)))
            failures = _heuristic_logic_failure_count(report.failure_vector) if report.failure_vector else 0
            if float((report.dimensions or {}).get("budget_excess", 0.0) or 0.0) > 0:
                failures += 1
            result["planner_failures"] = int(failures)
            result["planner_issues"] = [
                "{}: {}".format(issue.code, str(issue.message)[:200])
                for issue in report.issues or []
                if str(issue.category) in _LOGIC_CATEGORIES
            ][:8]
            result["report"] = report
        except Exception as exc:
            result["planner_error"] = "{}: {}".format(type(exc).__name__, exc)
        return result


def _checks_text(evaluation: Mapping[str, Any]) -> str:
    lines = []
    if evaluation.get("schema_ok") and evaluation.get("commonsense_ok"):
        lines.append("- Common-sense rules: pass")
    else:
        lines.append("- Common-sense rules: FAIL")
        lines.extend("    " + message for message in evaluation.get("commonsense_errors") or ["schema check failed"])
    issues = evaluation.get("planner_issues") or []
    if issues:
        lines.append("- The planner's own checks (from its parser; may be incomplete) report:")
        lines.extend("    " + issue for issue in issues)
    else:
        lines.append("- The planner's own checks (from its parser; may be incomplete) report no failure.")
    return "\n".join(lines)


def _build_messages(task: Any, view: str, evaluation: Mapping[str, Any], feedback: List[str], queries: List[Dict[str, Any]],
                    candidates: Mapping[str, List[str]]) -> List[Dict[str, str]]:
    parts = [
        "REQUEST:\n{}".format(str(getattr(task, "nature_language", "") or "").strip()),
        "TRIP: {} traveler(s) from {} to {}, {} day(s).".format(
            getattr(task, "people_number", "?"), getattr(task, "start_city", "?"), getattr(task, "target_city", "?"), getattr(task, "days", "?")),
        "PLAN:\n" + view,
        "CHECKS:\n" + _checks_text(evaluation),
    ]
    if feedback:
        parts.append("RESULT OF YOUR LAST ROUND:\n" + "\n".join("- " + line for line in feedback))
    if queries:
        lines = []
        for item in queries:
            lines.append("query {}:".format(item.get("query")))
            lines.extend("    " + row for row in item.get("results") or ["(no results)"])
        parts.append("QUERY RESULTS:\n" + "\n".join(lines))
    candidate_lines = []
    for title, rows in candidates.items():
        if rows:
            candidate_lines.append(title + ":")
            candidate_lines.extend("    " + row for row in rows)
    if candidate_lines:
        parts.append("CANDIDATES NOT IN THE PLAN:\n" + "\n".join(candidate_lines))
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "\n\n".join(parts)}]


def _call_llm(llm: Any, messages: List[Dict[str, str]], max_tokens: int, timeout: float) -> str:
    saved = {}
    for name, value in (("max_tokens", max_tokens), ("timeout", timeout)):
        if hasattr(llm, name):
            saved[name] = getattr(llm, name)
            setattr(llm, name, value)
    try:
        return llm(messages, one_line=False, json_mode=True)
    finally:
        for name, value in saved.items():
            setattr(llm, name, value)


def run_llm_edit_stage(
    raw_query: Mapping[str, Any],
    task: Any,
    state: Any,
    env_adapter: Any,
    scorer: Any,
    backbone_llm: Any,
    deadline: float,
    config: Mapping[str, Any],
    lang: str = "en",
) -> Dict[str, Any]:
    started = time.time()
    rounds = int(config.get("llm_edit_rounds", 5))
    max_tokens = int(config.get("llm_edit_max_tokens", 3000))
    llm_timeout = float(config.get("llm_edit_timeout", 45.0))
    log: Dict[str, Any] = {"enabled": True, "rounds": [], "accepted_rounds": 0}
    if not _is_usable_llm(backbone_llm):
        log.update(status="skipped", reason="no LLM")
        return log
    if state.best_plan is None or not (state.best_plan.plan_json or {}).get("itinerary"):
        log.update(status="skipped", reason="no plan")
        return log

    context = ToolContext(task=task, pool=state.candidate_pool, state=state, env_adapter=env_adapter, deadline=deadline)
    catalog = Catalog(context)
    finisher = Finisher(context, catalog)
    evaluate = _Evaluator(raw_query, task, state.candidate_pool, scorer, lang)

    log["before_plan"] = dict(state.best_plan.plan_json)
    current = EditPlan(state.best_plan.plan_json)
    locks = Locks()
    current_eval = evaluate(current.clean())
    log["initial"] = {k: current_eval.get(k) for k in ("schema_ok", "commonsense_ok", "planner_failures")}
    feedback: List[str] = []
    queries: List[Dict[str, Any]] = []
    limits = {"attraction": int(config.get("llm_edit_candidate_attractions", 20)),
              "restaurant": int(config.get("llm_edit_candidate_restaurants", 15)),
              "hotel": int(config.get("llm_edit_candidate_hotels", 8))}

    for round_index in range(rounds):
        remaining = deadline - time.time()
        if remaining < min(llm_timeout, 20.0) + 12.0:
            log["stop"] = "time"
            break
        record: Dict[str, Any] = {"round": round_index + 1}
        view, id_map = render_plan(current, locks, annotate=catalog.annotate)
        in_plan = {norm(a.get("position")) for _, _, a in current.iter_all() if a.get("position")}
        candidates = {
            "Attractions": catalog.candidates("attraction", in_plan, task.nature_language, limits["attraction"]),
            "Restaurants": catalog.candidates("restaurant", in_plan, task.nature_language, limits["restaurant"]),
            "Hotels": catalog.candidates("hotel", in_plan, task.nature_language, limits["hotel"]),
        }
        messages = _build_messages(task, view, current_eval, feedback, queries, candidates)
        record["prompt_chars"] = sum(len(m["content"]) for m in messages)
        record["prompt"] = messages[-1]["content"][:40000]
        t0 = time.time()
        try:
            raw = _call_llm(backbone_llm, messages, max_tokens, min(llm_timeout, remaining - 10.0))
        except Exception as exc:
            record.update(result="llm_error", error="{}: {}".format(type(exc).__name__, exc)[:300], llm_s=round(time.time() - t0, 2))
            log["rounds"].append(record)
            break
        record["llm_s"] = round(time.time() - t0, 2)
        record["raw"] = str(raw)[:20000]
        parsed = parse_json_object(raw)
        record["requirements"] = parsed.get("requirements") if isinstance(parsed.get("requirements"), list) else None
        ops = parsed.get("ops") if isinstance(parsed.get("ops"), list) else []
        record["ops"] = ops
        done = bool(parsed.get("done"))
        if not ops:
            record["result"] = "no_ops" if parsed else "unparsed_reply"
            log["rounds"].append(record)
            if not parsed:
                feedback = ["your reply was not valid JSON"]
                continue
            break

        candidate, candidate_locks, op_results, queries = apply_ops(current, locks, ops, id_map, catalog)
        record["op_results"] = [item.to_dict() for item in op_results]
        feedback = ["op {} {}: {}{}".format(item.index + 1, item.op, item.status, (" - " + item.message) if item.message else "")
                    for item in op_results]
        edits = [item for item in op_results if item.status == "ok" and item.op != "query"]
        if not edits:
            record["result"] = "only_queries" if queries else "no_valid_ops"
            log["rounds"].append(record)
            if done and not queries:
                break
            continue

        finished, conflicts = finisher.finish(candidate, candidate_locks)
        if conflicts:
            # Keep, in order, the operations that can be scheduled; drop the ones that cause conflicts.
            record["conflicts"] = conflicts[:10]
            partial_plan, partial_locks, kept, dropped = current, locks, [], []
            chain: Dict[int, int] = {}
            for item in op_results:
                if item.status != "ok" or item.op == "query":
                    continue
                trial_chain = dict(chain)
                trial, trial_locks, single, _ = apply_ops(partial_plan, partial_locks, [ops[item.index]], id_map, catalog,
                                                          chain=trial_chain)
                if not single or single[0].status != "ok":
                    dropped.append("op {} {}: {}".format(item.index + 1, item.op, single[0].message if single else "failed"))
                    continue
                _, trial_conflicts = finisher.finish(trial, trial_locks)
                if trial_conflicts:
                    dropped.append("op {} {}: {}".format(item.index + 1, item.op, "; ".join(trial_conflicts[:2])))
                    continue
                partial_plan, partial_locks, chain = trial, trial_locks, trial_chain
                kept.append(item.index + 1)
            record["kept_ops"], record["dropped_ops"] = kept, dropped[:10]
            if not kept:
                record["result"] = "conflict"
                feedback.append("NOT APPLIED. The program could not schedule the result without breaking your decisions:")
                feedback.extend("  " + item for item in conflicts[:8])
                log["rounds"].append(record)
                continue
            feedback.append("Your operations together could not be scheduled, so only ops {} were kept. Dropped:".format(kept))
            feedback.extend("  " + item for item in dropped[:8])
            finished, conflicts = finisher.finish(partial_plan, partial_locks)
            candidate_locks = partial_locks
        plan = finished.clean()
        lock_problems = check_locks(finished, candidate_locks)
        evaluation = evaluate(plan)
        record["eval"] = {k: evaluation.get(k) for k in ("schema_ok", "commonsense_ok", "planner_failures")}
        reason = None
        if not (evaluation["schema_ok"] and evaluation["commonsense_ok"]):
            if current_eval["schema_ok"] and current_eval["commonsense_ok"]:
                reason = "the result breaks common-sense rules:\n" + "\n".join("  " + m for m in evaluation["commonsense_errors"])
            elif len(evaluation["commonsense_errors"]) > len(current_eval["commonsense_errors"]):
                reason = "the result has more common-sense errors than before"
        if reason is None and lock_problems:
            reason = "locks broken: " + "; ".join(lock_problems[:5])
        if reason is None and evaluation["planner_failures"] is not None and current_eval["planner_failures"] is not None \
                and evaluation["planner_failures"] > current_eval["planner_failures"]:
            reason = "the planner's own checks got worse ({} -> {} failures): {}".format(
                current_eval["planner_failures"], evaluation["planner_failures"], "; ".join(evaluation["planner_issues"][:4]))
        if reason is not None:
            record.update(result="rejected", reason=reason[:1200])
            feedback.append("NOT APPLIED: " + reason)
            log["rounds"].append(record)
            continue

        current, locks, current_eval = finished, candidate_locks, evaluation
        log["accepted_rounds"] += 1
        record.update(result="accepted", locks=locks.to_log())
        feedback.append("APPLIED. The plan below includes these edits.")
        log["rounds"].append(record)
        if done:
            break

    if log["accepted_rounds"]:
        final_plan = current.clean()
        candidate = CandidatePlan(label="llm_edit", plan=final_plan, source="llm_edit")
        report = current_eval.get("report")
        if report is None:
            try:
                report = scorer.score(_public(raw_query), task, state.candidate_pool, candidate)
            except Exception:
                report = None
        candidate.score = report
        state.best_plan = candidate
        if report is not None:
            state.best_score = report
            state.failure_vector = report.failure_vector
        state.candidate_plans.append(candidate)
    log["final"] = {k: current_eval.get(k) for k in ("schema_ok", "commonsense_ok", "planner_failures")}
    log["final_locks"] = locks.to_log()
    log["elapsed_s"] = round(time.time() - started, 2)
    log["status"] = "ok"
    return log


__all__ = ["run_llm_edit_stage", "commonsense_messages"]
