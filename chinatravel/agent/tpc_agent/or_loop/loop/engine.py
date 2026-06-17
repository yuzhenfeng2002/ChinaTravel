"""TPC V2 cyclic OR-loop engine."""

import os
import time
from typing import Any, Dict, Mapping, Optional

from ..core.ir import ActionName, CandidatePlan, CandidatePool, LoopState, RepairIntent, ScoreReport, ToolName
from ..core.logging import write_json_log
from ..data.candidate_expander import CandidateExpander
from ..data.env_adapter import EnvAdapter
from ..director.blackboard import Blackboard
from ..director.deterministic_director import DeterministicDirector
from ..director.llm_director import LLMDirector
from ..director.router import IntentRouter
from ..parse.query_parser import parse_task
from ..planning.initial_planner import build_initial_plan
from ..scoring.deterministic_scorer import DeterministicScorer
from ..scoring.official_wrapper import hydrate_official_query
from ..scoring.score_tuple import as_tuple
from ..tools.add_remove_activity import AddRemoveActivityTool
from ..tools.base import ToolContext
from ..tools.budget_repair import BudgetRepairTool
from ..tools.expand_candidates import ExpandCandidatesTool
from ..tools.final_repair import FinalRepairTool
from ..tools.local_search import LocalSearchTool
from ..tools.milp_optimize import MilpOptimizeTool
from ..tools.quality_enrichment import QualityEnrichmentTool
from ..tools.replace_entity import ReplaceEntityTool
from ..tools.time_window_repair import TimeWindowRepairTool
from ..tools.transport_repair import TransportRepairTool
from .acceptance import should_accept
from .termination import should_terminate


class TPCV2Engine:
    def __init__(
        self,
        lang: str = "en",
        backbone_llm: Any = None,
        total_timeout: float = 300.0,
        config: Optional[Mapping[str, Any]] = None,
        log_dir: Optional[str] = None,
    ):
        self.lang = lang
        self.backbone_llm = backbone_llm
        self.total_timeout = float(total_timeout or 300.0)
        self.config = _config(config or {})
        self.log_dir = log_dir
        self.scorer = DeterministicScorer(lang=lang, use_official=True)
        self.router = IntentRouter()
        self.state: Optional[LoopState] = None
        self.logs: Dict[str, Any] = {}

    def run(self, query: Mapping[str, Any], prob_idx: Any = None, oracle_translation: bool = False) -> tuple[bool, Dict[str, Any]]:
        started = time.time()
        deadline = started + self.total_timeout
        uid = _uid(query, prob_idx)
        log: Dict[str, Any] = {
            "uid": uid,
            "planner_version": "or_loop_v2",
            "status": "started",
            "config": dict(self.config),
            "exceptions": [],
        }
        self.logs = log
        self.state = None
        try:
            scoring_query = hydrate_official_query(dict(query or {}), lang=self.lang)
            task = parse_task(
                scoring_query,
                backbone_llm=self.backbone_llm,
                oracle_translation=bool(oracle_translation or scoring_query.get("hard_logic_py") or scoring_query.get("hard_logic")),
            )
            if not task.uid:
                task.uid = uid
            uid = task.uid or uid
            log["uid"] = uid
            log["parsed_task"] = task.to_dict()

            env_adapter = EnvAdapter(lang=self.lang)
            pool = CandidateExpander(env_adapter).build_initial_pool(task, env_adapter=env_adapter)
            log["candidate_counts"] = pool.counts()
            log["candidate_pool_metadata"] = pool.metadata

            initial = build_initial_plan(task, pool, env_adapter=env_adapter, deadline=deadline, lang=self.lang)
            state = LoopState(task=task, candidate_pool=pool, started_at=started, deadline=deadline)
            self.state = state
            state.best_plan = initial
            state.candidate_plans.append(initial)

            initial_repaired = _final_repair_candidate(initial, state, env_adapter, deadline)
            if initial_repaired is not None:
                state.best_plan = initial_repaired
                state.candidate_plans[-1] = initial_repaired
            state.best_score = self.scorer.score(scoring_query, task, state.candidate_pool, state.best_plan)
            state.failure_vector = state.best_score.failure_vector
            log["initial_score"] = state.best_score.to_dict()

            blackboard = Blackboard(state)
            tools = _tool_registry()

            while not should_terminate(
                state,
                max_rounds=self.config["max_rounds"],
                patience=self.config["patience"],
                deadline=deadline,
                min_time_left=2.0,
            ):
                round_log = {"round": state.round_index, "tool_calls": [], "accepted_candidates": []}
                top = blackboard.top_k(self.config["top_k"])
                base_report = state.best_score or self.scorer.score(scoring_query, task, state.candidate_pool, state.best_plan)
                det_intents = DeterministicDirector().generate(state, base_report)
                if self.config["enable_llm_director"] or self.config["enable_llm_critic"]:
                    intents = LLMDirector(self.backbone_llm, enabled=True).generate(state, base_report, det_intents)
                else:
                    intents = det_intents
                state.intents = intents
                for intent in intents[:8]:
                    if time.time() >= deadline - 1.0:
                        break
                    if not self.router.applicable(intent, state):
                        continue
                    tool_name = self.router.route(intent, state)
                    tool = tools.get(tool_name)
                    if tool is None:
                        continue
                    for base_candidate in _base_candidates_for_tool(state, top, tool_name, self.config["top_k"]):
                        if time.time() >= deadline - 1.0:
                            break
                        context_state = _context_state_for_base(state, base_candidate)
                        context = ToolContext(task=task, pool=state.candidate_pool, state=context_state, env_adapter=env_adapter, deadline=deadline)
                        result = tool.run(context, intent)
                        result.logs.setdefault("base_label", base_candidate.label if base_candidate else None)
                        blackboard.add_tool_result(result)
                        if _tool_result_failed(result):
                            state.tool_failures.append(
                                {
                                    "round": state.round_index,
                                    "intent": intent.to_dict(),
                                    "tool": tool_name,
                                    "status": result.status,
                                    "error": result.error,
                                    "candidate_count": len(result.candidates or []),
                                }
                            )
                        if result.intents:
                            blackboard.add_intents(result.intents)
                        if result.updated_pool is not None and state.best_plan is not None:
                            state.best_score = self.scorer.score(scoring_query, task, state.candidate_pool, state.best_plan)
                            state.failure_vector = state.best_score.failure_vector
                        round_log["tool_calls"].append(result.to_dict())
                        for candidate in list(result.candidates or []):
                            repaired = _final_repair_candidate(candidate, state, env_adapter, deadline)
                            candidate_to_score = repaired or candidate
                            score = self.scorer.score(scoring_query, task, state.candidate_pool, candidate_to_score)
                            candidate_to_score.score = score
                            state.candidate_plans.append(candidate_to_score)
                            if should_accept(state.best_plan, candidate_to_score):
                                state.best_plan = candidate_to_score
                                state.best_score = score
                                state.failure_vector = score.failure_vector
                                state.no_improvement_rounds = 0
                                round_log["accepted_candidates"].append(candidate_to_score.label)
                            else:
                                state.rejected_candidates.append(candidate_to_score)
                                round_log.setdefault("rejected_candidates", []).append(
                                    {
                                        "label": candidate_to_score.label,
                                        "score_tuple": list(score.score_tuple or []),
                                        "issues": [issue.code for issue in list(score.issues or [])[:5]],
                                    }
                                )
                        if result.updated_pool is not None:
                            break
                if not round_log["accepted_candidates"]:
                    state.no_improvement_rounds += 1
                state.loop_logs.append(round_log)
                state.round_index += 1

            quality_log = _post_pass_quality_enrichment(
                state,
                scorer=self.scorer,
                query=scoring_query,
                task=task,
                env_adapter=env_adapter,
                deadline=deadline,
                config=self.config,
            )
            if quality_log:
                log["quality_enrichment"] = quality_log
                state.metadata["quality_enrichment"] = quality_log

            best = state.best_plan.plan_json if state.best_plan else _minimal_plan(task)
            best = dict(best)
            best["elapsed_time(sec)"] = time.time() - started
            if _schema_accepts_planner_version(best):
                best["planner_version"] = "or_loop_v2"
            log.update(
                {
                    "status": "ok",
                    "loop_rounds": state.round_index,
                    "termination_reason": state.metadata.get("termination_reason"),
                    "tool_calls": [result.to_dict() for result in state.tool_results],
                    "score_history": [
                        {"label": candidate.label, "score_tuple": candidate.score.score_tuple if candidate.score else []}
                        for candidate in state.candidate_plans
                    ],
                    "accepted_candidates": [state.best_plan.label if state.best_plan else None],
                    "final_score_report": state.best_score.to_dict() if state.best_score else None,
                    "metadata": dict(state.metadata or {}),
                    "best_label": state.best_plan.label if state.best_plan else None,
                    "elapsed_time(sec)": best["elapsed_time(sec)"],
                }
            )
            self.logs = log
            self._write_log(uid, log)
            return True, best
        except Exception as exc:
            log["status"] = "error"
            log["exceptions"].append({"type": type(exc).__name__, "message": str(exc)})
            self.logs = log
            self._write_log(uid, log)
            return False, {"error": "{}: {}".format(type(exc).__name__, exc), "elapsed_time(sec)": time.time() - started}

    def _write_log(self, uid: str, payload: Mapping[str, Any]) -> None:
        if not self.log_dir:
            return
        write_json_log(os.path.join(self.log_dir, "or_loop", "{}.json".format(uid or "unknown")), payload)


class OrLoopEngine(TPCV2Engine):
    pass


def _tool_registry():
    return {
        ToolName.EXPAND_CANDIDATES.value: ExpandCandidatesTool(),
        ToolName.REPLACE_ENTITY.value: ReplaceEntityTool(),
        ToolName.ADD_ACTIVITY.value: AddRemoveActivityTool(),
        ToolName.REMOVE_ACTIVITY.value: AddRemoveActivityTool(),
        ToolName.ADD_REMOVE_ACTIVITY.value: AddRemoveActivityTool(),
        ToolName.TRANSPORT_REPAIR.value: TransportRepairTool(),
        ToolName.TIME_WINDOW_REPAIR.value: TimeWindowRepairTool(),
        ToolName.BUDGET_REPAIR.value: BudgetRepairTool(),
        ToolName.QUALITY_ENRICHMENT.value: QualityEnrichmentTool(),
        ToolName.LOCAL_SEARCH.value: LocalSearchTool(),
        ToolName.MILP_OPTIMIZE.value: MilpOptimizeTool(),
        ToolName.MILP.value: MilpOptimizeTool(),
        ToolName.FINAL_REPAIR.value: FinalRepairTool(),
    }


def _base_candidates_for_tool(state: LoopState, top: list[CandidatePlan], tool_name: str, limit: int) -> list[CandidatePlan]:
    if tool_name in {ToolName.EXPAND_CANDIDATES.value, ToolName.MILP_OPTIMIZE.value, ToolName.MILP.value}:
        return [state.best_plan] if state.best_plan else []
    max_bases = max(1, min(2, int(limit or 1)))
    candidates = []
    for candidate in [state.best_plan] + list(top or []) + list(reversed(state.candidate_plans[-max_bases * 3 :])):
        if candidate is None:
            continue
        key = (candidate.label, id(candidate.plan_json))
        if any(existing[0] == key for existing in candidates):
            continue
        candidates.append((key, candidate))
        if len(candidates) >= max_bases:
            break
    return [candidate for _, candidate in candidates]


def _context_state_for_base(state: LoopState, base_candidate: CandidatePlan) -> LoopState:
    return LoopState(
        task=state.task,
        candidate_pool=state.candidate_pool,
        candidate_plans=state.candidate_plans,
        best_plan=base_candidate,
        best_score=base_candidate.score,
        failure_vector=state.failure_vector,
        deadline=state.deadline,
    )


def _final_repair_candidate(candidate: CandidatePlan, state: LoopState, env_adapter: Any, deadline: float) -> Optional[CandidatePlan]:
    if candidate.metadata.get("skip_engine_final_repair"):
        return candidate
    temp_state = LoopState(task=state.task, candidate_pool=state.candidate_pool, best_plan=candidate, deadline=deadline)
    context = ToolContext(task=state.task, pool=state.candidate_pool, state=temp_state, env_adapter=env_adapter, deadline=deadline)
    result = FinalRepairTool().run(context)
    state.tool_results.append(result)
    return result.candidates[0] if result.candidates else None


def _post_pass_quality_enrichment(
    state: LoopState,
    scorer: DeterministicScorer,
    query: Mapping[str, Any],
    task: Any,
    env_adapter: Any,
    deadline: float,
    config: Mapping[str, Any],
) -> Dict[str, Any]:
    if not config.get("enable_quality_enrichment", True):
        return {}
    if state.best_plan is None or state.best_score is None:
        return {}
    before = _quality_score_summary(state.best_score)
    target_dav = float(config.get("quality_target_dav", 0.75))
    target_ddr = float(config.get("quality_target_ddr", 1.0))
    if before["dav"] >= target_dav and before["ddr"] >= target_ddr:
        return {"status": "skipped", "reason": "quality_targets_met", "before": before}
    if not _score_hard_pass(state.best_score):
        return {"status": "skipped", "reason": "incumbent_not_hard_pass", "before": before}
    if deadline - time.time() < float(config.get("quality_min_time_left", 5.0)):
        return {"status": "skipped", "reason": "too_little_time", "before": before}

    intent = RepairIntent(
        action=ActionName.IMPROVE_DAV_DDR.value,
        target_type="global",
        reason="Improve DAV/DDR after hard-pass itinerary.",
        priority=4,
        confidence=1.0,
        source="post_pass_quality_enrichment",
        tool_hint=ToolName.QUALITY_ENRICHMENT.value,
        constraint_delta={
            "target_dav": target_dav,
            "target_ddr": target_ddr,
            "target_meals_per_day": int(config.get("quality_target_meals_per_day", 3)),
            "target_attractions_per_day": int(config.get("quality_target_attractions_per_day", 3)),
        },
    )
    context = ToolContext(task=task, pool=state.candidate_pool, state=state, env_adapter=env_adapter, deadline=deadline)
    tools = []
    if config.get("quality_use_local_search", True):
        tools.append(LocalSearchTool())
    tools.append(QualityEnrichmentTool())

    summary: Dict[str, Any] = {"status": "ran", "before": before, "tool_results": [], "accepted": [], "rejected": []}
    for tool in tools:
        if deadline - time.time() < 2.0:
            summary["stopped_reason"] = "time_budget"
            break
        result = tool.run(context, intent)
        state.tool_results.append(result)
        summary["tool_results"].append(
            {
                "tool": result.tool_name,
                "status": result.status,
                "error": result.error,
                "candidate_count": len(result.candidates or []),
                "logs": result.logs,
            }
        )
        _score_quality_candidates(result.candidates or [], state, scorer, query, env_adapter, deadline, summary)

    if (
        config.get("use_gurobi")
        and config.get("quality_use_milp", True)
        and (state.best_score and (state.best_score.dav < target_dav or state.best_score.ddr < target_ddr))
        and deadline - time.time() >= float(config.get("quality_milp_min_time_left", 12.0))
    ):
        milp_intent = RepairIntent(
            action=ActionName.USE_MILP_FOR_GLOBAL_RESELECTION.value,
            target_type="global",
            reason="Gurobi high-density reselection for DAV/DDR improvement.",
            priority=4,
            confidence=1.0,
            source="post_pass_quality_enrichment",
            tool_hint=ToolName.MILP_OPTIMIZE.value,
            constraint_delta={
                "template_hints": [_high_density_template(task)],
                "time_limit": int(config.get("quality_milp_time_limit", 8)),
            },
        )
        result = MilpOptimizeTool().run(context, milp_intent)
        state.tool_results.append(result)
        summary["tool_results"].append(
            {
                "tool": result.tool_name,
                "status": result.status,
                "error": result.error,
                "candidate_count": len(result.candidates or []),
                "logs": result.logs,
            }
        )
        _score_quality_candidates(result.candidates or [], state, scorer, query, env_adapter, deadline, summary)

    summary["after"] = _quality_score_summary(state.best_score) if state.best_score else before
    summary["improved"] = bool(summary["accepted"])
    return summary


def _score_quality_candidates(
    candidates: list[CandidatePlan],
    state: LoopState,
    scorer: DeterministicScorer,
    query: Mapping[str, Any],
    env_adapter: Any,
    deadline: float,
    summary: Dict[str, Any],
) -> None:
    for candidate in list(candidates or []):
        if deadline - time.time() < 1.0:
            summary["stopped_reason"] = "time_budget"
            return
        repaired = _final_repair_candidate(candidate, state, env_adapter, deadline)
        candidate_to_score = repaired or candidate
        score = scorer.score(query, state.task, state.candidate_pool, candidate_to_score)
        candidate_to_score.score = score
        state.candidate_plans.append(candidate_to_score)
        accept_reason = _quality_accept_reason(state.best_score, candidate_to_score)
        if accept_reason:
            state.best_plan = candidate_to_score
            state.best_score = score
            state.failure_vector = score.failure_vector
            state.no_improvement_rounds = 0
            summary["accepted"].append(
                {
                    "label": candidate_to_score.label,
                    "score_tuple": list(score.score_tuple or []),
                    "dav": score.dav,
                    "ddr": score.ddr,
                    "source": candidate_to_score.source,
                    "reason": accept_reason,
                }
            )
        else:
            state.rejected_candidates.append(candidate_to_score)
            summary["rejected"].append(
                {
                    "label": candidate_to_score.label,
                    "score_tuple": list(score.score_tuple or []),
                    "dav": score.dav,
                    "ddr": score.ddr,
                    "hard_pass": _score_hard_pass(score),
                    "issues": [issue.code for issue in list(score.issues or [])[:5]],
                }
            )


def _score_hard_pass(report: Optional[ScoreReport]) -> bool:
    if report is None:
        return False
    evaluation = dict(report.evaluation or {})
    if (
        evaluation.get("official_available")
        and evaluation.get("schema_ok") is True
        and evaluation.get("commonsense_ok") is True
        and evaluation.get("hard_logic_ok") is True
    ):
        return True
    dimensions = dict(report.dimensions or {})
    if dimensions.get("schema_ok", 0.0) < 1.0:
        return False
    if dimensions.get("commonsense_ok", 0.0) < 1.0:
        return False
    if dimensions.get("hard_logic_ok", 0.0) < 1.0:
        return False
    vector = report.failure_vector
    if vector and (vector.total_failures() or vector.solver_failures or vector.llm_failures):
        return False
    if any(int(issue.severity or 3) <= 2 for issue in report.issues or []):
        return False
    return True


def _quality_accept_reason(current_score: Optional[ScoreReport], candidate: CandidatePlan) -> str:
    candidate_score = candidate.score
    if not _score_hard_pass(candidate_score):
        return ""
    if current_score is None:
        return "no_incumbent"
    current_dav = float(current_score.dav or 0.0)
    current_ddr = float(current_score.ddr or 0.0)
    candidate_dav = float(candidate_score.dav or 0.0)
    candidate_ddr = float(candidate_score.ddr or 0.0)
    current_quality = current_dav + current_ddr
    candidate_quality = candidate_dav + candidate_ddr
    ddr_gain = candidate_ddr - current_ddr
    dav_drop = current_dav - candidate_dav
    if ddr_gain > 0.08 and dav_drop <= max(0.12, ddr_gain * 0.75):
        return "ddr_gap"
    if candidate_quality < current_quality - 1e-9:
        return ""
    if should_accept(CandidatePlan(label="incumbent", plan={"itinerary": [{"activities": [1]}]}, score=current_score), candidate):
        return "score_tuple"
    if candidate_quality <= current_quality + 1e-9:
        return ""
    if float(candidate_score.att or 0.0) > float(current_score.att or 0.0) + 30.0 and candidate_quality < current_quality + 0.08:
        return ""
    return "dav_ddr_sum"


def _quality_score_summary(report: ScoreReport) -> Dict[str, Any]:
    return {
        "dav": float(report.dav or 0.0),
        "ddr": float(report.ddr or 0.0),
        "att": float(report.att or 0.0),
        "total_cost": float(report.total_cost or 0.0),
        "score_tuple": list(report.score_tuple or []),
    }


def _high_density_template(task: Any) -> Dict[str, Any]:
    days = max(1, int(getattr(task, "days", 1) or 1))
    slots = []
    for day in range(1, days + 1):
        slots.extend(
            [
                _slot(day, "restaurant", "breakfast", "07:30", "08:15"),
                _slot(day, "attraction", "", "09:00", "10:00"),
                _slot(day, "attraction", "", "10:30", "11:30"),
                _slot(day, "restaurant", "lunch", "12:00", "13:00"),
                _slot(day, "attraction", "", "14:00", "15:00"),
                _slot(day, "attraction", "", "15:30", "16:30"),
                _slot(day, "restaurant", "dinner", "18:00", "19:00"),
            ]
        )
    return {"name": "quality_high_density", "slots": slots}


def _slot(day: int, kind: str, meal: str, start: str, end: str) -> Dict[str, Any]:
    return {
        "id": "{}_{}_{}_{}".format(kind, meal or "visit", day, start.replace(":", "")),
        "day": day,
        "kind": kind,
        "meal": meal,
        "start": start,
        "end": end,
    }


def _config(values: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "max_rounds": int(values.get("max_rounds", os.environ.get("TPC_V2_MAX_ROUNDS", 4))),
        "patience": int(values.get("patience", os.environ.get("TPC_V2_PATIENCE", 2))),
        "top_k": int(values.get("top_k", os.environ.get("TPC_V2_TOP_K", 4))),
        "enable_llm_critic": _env_bool("TPC_V2_ENABLE_LLM_CRITIC", values.get("enable_llm_critic", False)),
        "enable_llm_director": _env_bool("TPC_V2_ENABLE_LLM_DIRECTOR", values.get("enable_llm_director", False)),
        "use_gurobi": _env_bool("TPC_V2_USE_GUROBI", values.get("use_gurobi", False)),
        "enable_quality_enrichment": _env_bool("TPC_V2_ENABLE_QUALITY_ENRICHMENT", values.get("enable_quality_enrichment", True)),
        "quality_target_dav": float(values.get("quality_target_dav", os.environ.get("TPC_V2_QUALITY_TARGET_DAV", 0.75))),
        "quality_target_ddr": float(values.get("quality_target_ddr", os.environ.get("TPC_V2_QUALITY_TARGET_DDR", 1.0))),
        "quality_target_meals_per_day": int(values.get("quality_target_meals_per_day", os.environ.get("TPC_V2_QUALITY_TARGET_MEALS_PER_DAY", 3))),
        "quality_target_attractions_per_day": int(values.get("quality_target_attractions_per_day", os.environ.get("TPC_V2_QUALITY_TARGET_ATTRACTIONS_PER_DAY", 3))),
        "quality_use_local_search": _env_bool("TPC_V2_QUALITY_USE_LOCAL_SEARCH", values.get("quality_use_local_search", True)),
        "quality_use_milp": _env_bool("TPC_V2_QUALITY_USE_MILP", values.get("quality_use_milp", True)),
        "quality_min_time_left": float(values.get("quality_min_time_left", os.environ.get("TPC_V2_QUALITY_MIN_TIME_LEFT", 5.0))),
        "quality_milp_min_time_left": float(values.get("quality_milp_min_time_left", os.environ.get("TPC_V2_QUALITY_MILP_MIN_TIME_LEFT", 12.0))),
        "quality_milp_time_limit": int(values.get("quality_milp_time_limit", os.environ.get("TPC_V2_QUALITY_MILP_TIME_LIMIT", 8))),
        "log_level": values.get("log_level", os.environ.get("TPC_V2_LOG_LEVEL", "INFO")),
    }


def _env_bool(name: str, default: Any) -> bool:
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    return str(value).strip().casefold() in {"1", "true", "yes", "y", "on"}


def _uid(query: Mapping[str, Any], prob_idx: Any) -> str:
    for key in ("uid", "id", "query_id", "prob_idx"):
        if isinstance(query, Mapping) and query.get(key):
            return str(query[key])
    return str(prob_idx or "unknown")


def _minimal_plan(task) -> Dict[str, Any]:
    return {
        "people_number": max(1, int(task.people_number or 1)),
        "start_city": task.start_city,
        "target_city": task.target_city,
        "itinerary": [{"day": day, "activities": []} for day in range(1, max(1, int(task.days or 1)) + 1)],
    }


def _schema_accepts_planner_version(plan: Mapping[str, Any]) -> bool:
    try:
        from ...or_bridge.scoring import load_output_schema
        from chinatravel.evaluation.schema_constraint import validate_json

        candidate = dict(plan)
        candidate["planner_version"] = "or_loop_v2"
        return bool(validate_json(candidate, load_output_schema()))
    except Exception:
        return False


def _tool_result_failed(result) -> bool:
    if result.error:
        return True
    if result.status not in {"ok", "updated", "success"}:
        return True
    if result.updated_pool is None and not result.candidates and not result.plan:
        return True
    return False


__all__ = ["OrLoopEngine", "TPCV2Engine"]
