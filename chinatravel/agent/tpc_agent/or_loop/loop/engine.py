"""TPC V2 cyclic OR-loop engine."""

import copy
import json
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
from ..parse.llm_parser_auditor import audit_and_apply as audit_parser_with_llm
from ..planning.initial_planner import build_initial_plan
from ..scoring.deterministic_scorer import DeterministicScorer
from ..scoring.official_wrapper import evaluate_official, evaluate_visible_environment, hydrate_official_query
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
        self.scorer = DeterministicScorer(lang=lang, use_official=self.config.get("use_official_eval", True))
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
            raw_query = dict(query or {})
            scoring_query = (
                hydrate_official_query(raw_query, lang=self.lang)
                if self.config.get("use_official_eval", True)
                else raw_query
            )
            task = parse_task(
                raw_query,
                backbone_llm=self.backbone_llm,
                oracle_translation=bool(oracle_translation or raw_query.get("hard_logic_py") or raw_query.get("hard_logic")),
            )
            task, parser_audit = audit_parser_with_llm(
                raw_query,
                task,
                backbone_llm=self.backbone_llm,
                enabled=self.config.get("enable_llm_parser_audit", False),
                merge_confidence=float(self.config.get("llm_parser_audit_merge_confidence", 0.82)),
                block_confidence=float(self.config.get("llm_parser_audit_block_confidence", 0.55)),
            )
            if not task.uid:
                task.uid = uid
            uid = task.uid or uid
            log["uid"] = uid
            log["parsed_task"] = task.to_dict()
            if parser_audit.get("enabled"):
                log["llm_parser_audit"] = parser_audit

            env_adapter = EnvAdapter(lang=self.lang)
            pool = CandidateExpander(env_adapter).build_initial_pool(task, env_adapter=env_adapter)
            log["candidate_counts"] = pool.counts()
            log["candidate_pool_metadata"] = pool.metadata

            warm_candidates, warm_log = _load_warm_start_candidates(uid, task, self.config, self.log_dir)
            if warm_log.get("enabled"):
                log["warm_start"] = warm_log

            if warm_candidates and self.config.get("warm_start_prefer", True):
                initial = warm_candidates[0]
                warm_log["used_as_initial"] = initial.label
            else:
                initial = build_initial_plan(task, pool, env_adapter=env_adapter, deadline=deadline, lang=self.lang)
            state = LoopState(task=task, candidate_pool=pool, started_at=started, deadline=deadline)
            self.state = state
            state.best_plan = initial
            state.candidate_plans.append(initial)

            initial_is_warm = bool(initial.metadata.get("warm_start_existing_result"))
            initial_repaired = None
            if not (initial_is_warm and not self.config.get("warm_start_final_repair", False)):
                initial_repaired = _final_repair_candidate(initial, state, env_adapter, deadline)
            if initial_repaired is not None:
                state.best_plan = initial_repaired
                state.candidate_plans[-1] = initial_repaired
            state.best_score = self.scorer.score(scoring_query, task, state.candidate_pool, state.best_plan)
            state.best_plan.score = state.best_score
            state.failure_vector = state.best_score.failure_vector
            log["initial_score"] = state.best_score.to_dict()
            if initial_is_warm:
                warm_log.setdefault("scored_candidates", []).append(
                    _warm_start_score_log(state.best_plan, state.best_score, accepted=True, used_as_initial=True)
                )

            if warm_candidates and not self.config.get("warm_start_prefer", True):
                for warm_candidate in warm_candidates[: max(1, int(self.config.get("warm_start_max_candidates", 1)))]:
                    if time.time() >= deadline - 1.0:
                        break
                    _score_warm_start_candidate(
                        warm_candidate,
                        state,
                        scorer=self.scorer,
                        query=scoring_query,
                        env_adapter=env_adapter,
                        deadline=deadline,
                        config=self.config,
                        warm_log=warm_log,
                    )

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
                    if _trace_enabled():
                        route_event = {
                            "round": state.round_index,
                            "action": intent.action,
                            "target_type": intent.target_type,
                            "target_name": intent.target_name,
                            "source": intent.source,
                            "tool_hint": intent.tool_hint,
                            "selected_tool": tool_name,
                            "intent": intent.to_dict(),
                        }
                        round_log.setdefault("intent_routes", []).append(route_event)
                        state.metadata.setdefault("intent_route_traces", []).append(route_event)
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
                            state.candidate_pool = result.updated_pool
                            state.best_score = self.scorer.score(scoring_query, task, state.candidate_pool, state.best_plan)
                            state.best_plan.score = state.best_score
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
                backbone_llm=self.backbone_llm,
            )
            if quality_log:
                log["quality_enrichment"] = quality_log
                state.metadata["quality_enrichment"] = quality_log

            if self.config.get("enable_visible_environment_gate", True):
                visible_gate_log = _select_visible_environment_candidate(
                    raw_query,
                    state,
                    lang=self.lang,
                    deadline=deadline,
                    max_candidates=int(self.config.get("visible_environment_gate_max_candidates", 24)),
                )
                log["visible_environment_gate"] = visible_gate_log
                state.metadata["visible_environment_gate"] = visible_gate_log

            if self.config.get("enable_llm_edit", False):
                try:
                    from ..edit import run_llm_edit_stage

                    log["llm_edit"] = run_llm_edit_stage(
                        raw_query,
                        task,
                        state,
                        env_adapter,
                        self.scorer,
                        self.backbone_llm,
                        deadline,
                        self.config,
                        lang=self.lang,
                    )
                except Exception as exc:
                    log["llm_edit"] = {"enabled": True, "status": "error", "error": "{}: {}".format(type(exc).__name__, exc)}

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


def _load_warm_start_candidates(
    uid: str,
    task: Any,
    config: Mapping[str, Any],
    log_dir: Optional[str],
) -> tuple[list[CandidatePlan], Dict[str, Any]]:
    enabled = bool(config.get("warm_start_results", False))
    log: Dict[str, Any] = {
        "enabled": enabled,
        "uid": uid,
        "candidate_paths": [],
    }
    if not enabled:
        return [], log
    candidates: list[CandidatePlan] = []
    for directory in _warm_start_result_dirs(config, log_dir):
        path = os.path.join(directory, "{}.json".format(uid))
        record = {"path": path, "exists": os.path.exists(path)}
        log["candidate_paths"].append(record)
        if not os.path.exists(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
            plan = _sanitize_warm_start_plan(payload, task)
            if not _non_empty_plan(plan):
                record["status"] = "skipped_empty_or_error_plan"
                continue
            candidates.append(
                CandidatePlan(
                    label="warm_start_existing_result",
                    plan=plan,
                    source="warm_start_existing_result",
                    metadata={
                        "warm_start_existing_result": True,
                        "warm_start_path": path,
                        "skip_engine_final_repair": not bool(config.get("warm_start_final_repair", False)),
                    },
                )
            )
            record["status"] = "loaded"
            if len(candidates) >= max(1, int(config.get("warm_start_max_candidates", 1))):
                break
        except Exception as exc:
            record["status"] = "error"
            record["error"] = "{}: {}".format(type(exc).__name__, exc)
    log["loaded_count"] = len(candidates)
    return candidates, log


def _warm_start_result_dirs(config: Mapping[str, Any], log_dir: Optional[str]) -> list[str]:
    raw_dirs = []
    configured = str(config.get("warm_start_results_dir") or "").strip()
    if configured:
        raw_dirs.extend(item.strip() for item in configured.split(os.pathsep) if item.strip())
    if log_dir:
        method = os.path.basename(os.path.abspath(log_dir))
        root = os.path.dirname(os.path.dirname(os.path.abspath(log_dir)))
        raw_dirs.append(os.path.join(root, "results", method))
    raw_dirs.append(os.path.join(os.getcwd(), "results", "TPCAgent_deepseek_en"))
    result = []
    seen = set()
    for item in raw_dirs:
        path = os.path.abspath(os.path.expanduser(item))
        if path in seen:
            continue
        seen.add(path)
        result.append(path)
    return result


def _sanitize_warm_start_plan(payload: Any, task: Any) -> Dict[str, Any]:
    if isinstance(payload, Mapping) and isinstance(payload.get("plan"), Mapping):
        payload = payload.get("plan")
    if not isinstance(payload, Mapping):
        return {}
    plan = copy.deepcopy(dict(payload))
    plan.pop("elapsed_time(sec)", None)
    plan.pop("error", None)
    plan.setdefault("people_number", max(1, int(getattr(task, "people_number", 1) or 1)))
    plan.setdefault("start_city", getattr(task, "start_city", ""))
    plan.setdefault("target_city", getattr(task, "target_city", ""))
    itinerary = plan.get("itinerary")
    if not isinstance(itinerary, list):
        plan["itinerary"] = [
            {"day": day, "activities": []}
            for day in range(1, max(1, int(getattr(task, "days", 1) or 1)) + 1)
        ]
    return plan


def _score_warm_start_candidate(
    candidate: CandidatePlan,
    state: LoopState,
    scorer: DeterministicScorer,
    query: Mapping[str, Any],
    env_adapter: Any,
    deadline: float,
    config: Mapping[str, Any],
    warm_log: Dict[str, Any],
) -> None:
    candidate_to_score = candidate
    if config.get("warm_start_final_repair", False):
        repaired = _final_repair_candidate(candidate, state, env_adapter, deadline)
        if repaired is not None:
            candidate_to_score = repaired
    score = scorer.score(query, state.task, state.candidate_pool, candidate_to_score)
    candidate_to_score.score = score
    state.candidate_plans.append(candidate_to_score)
    accepted = should_accept(state.best_plan, candidate_to_score)
    if accepted:
        state.best_plan = candidate_to_score
        state.best_score = score
        state.failure_vector = score.failure_vector
        state.no_improvement_rounds = 0
    else:
        state.rejected_candidates.append(candidate_to_score)
    warm_log.setdefault("scored_candidates", []).append(
        _warm_start_score_log(candidate_to_score, score, accepted=accepted, used_as_initial=False)
    )


def _warm_start_score_log(
    candidate: Optional[CandidatePlan],
    score: Optional[ScoreReport],
    accepted: bool,
    used_as_initial: bool,
) -> Dict[str, Any]:
    if score is None:
        return {
            "label": candidate.label if candidate else None,
            "accepted": bool(accepted),
            "used_as_initial": bool(used_as_initial),
            "status": "unscored",
        }
    return {
        "label": candidate.label if candidate else None,
        "accepted": bool(accepted),
        "used_as_initial": bool(used_as_initial),
        "score_tuple": list(score.score_tuple or []),
        "dav": score.dav,
        "ddr": score.ddr,
        "att": score.att,
        "total_cost": score.total_cost,
        "hard_pass": _score_hard_pass(score),
        "issues": [issue.code for issue in list(score.issues or [])[:5]],
    }


def _non_empty_plan(plan: Mapping[str, Any]) -> bool:
    itinerary = plan.get("itinerary") if isinstance(plan, Mapping) else None
    return isinstance(itinerary, list) and any(
        isinstance(day, Mapping) and day.get("activities") for day in itinerary
    )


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
    backbone_llm: Any = None,
) -> Dict[str, Any]:
    if not config.get("enable_quality_enrichment", True):
        return {}
    if state.best_plan is None or state.best_score is None:
        return {}
    before = _quality_score_summary(state.best_score)
    target_dav = float(config.get("quality_target_dav", 1.0))
    target_ddr = float(config.get("quality_target_ddr", 1.0))
    target_att = float(config.get("quality_target_att_minutes", 15.0))
    if before["dav"] >= target_dav and before["ddr"] >= target_ddr and (before["att"] < 0 or before["att"] <= target_att):
        return {"status": "skipped", "reason": "quality_targets_met", "before": before}
    if not _score_hard_pass(state.best_score):
        return {"status": "skipped", "reason": "incumbent_not_hard_pass", "before": before}
    if deadline - time.time() < float(config.get("quality_min_time_left", 5.0)):
        return {"status": "skipped", "reason": "too_little_time", "before": before}

    fallback_plan = CandidatePlan(
        label="{}_pre_quality".format(state.best_plan.label),
        plan=copy.deepcopy(state.best_plan.plan_json),
        source="pre_quality_fallback",
        score=copy.deepcopy(state.best_score),
        metadata={"quality_fallback": True},
    )
    fallback_score = copy.deepcopy(state.best_score)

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
            "target_att_minutes": target_att,
            "target_meals_per_day": int(config.get("quality_target_meals_per_day", 3)),
            "target_attractions_per_day": int(config.get("quality_target_attractions_per_day", 4)),
            "max_neighbors": int(config.get("quality_local_search_max_neighbors", 24)),
            "max_start_candidates": int(config.get("quality_local_search_max_starts", 8)),
        },
    )
    context = ToolContext(task=task, pool=state.candidate_pool, state=state, env_adapter=env_adapter, deadline=deadline)
    targets = {
        "dav": target_dav,
        "ddr": target_ddr,
        "att_minutes": target_att,
    }
    llm_intents = []
    llm_guidance: Dict[str, Any] = {"status": "skipped"}
    if config.get("quality_use_llm_director", False) and (config.get("enable_llm_director") or config.get("enable_llm_critic")):
        try:
            llm_intents = LLMDirector(backbone_llm, enabled=True).generate(state, state.best_score, [intent])
            llm_guidance = {
                "status": "ok",
                "intent_count": len(llm_intents),
                "quality_intents": [item.to_dict() for item in _quality_only_intents(llm_intents)],
            }
        except Exception as exc:
            llm_guidance = {"status": "error", "error": "{}: {}".format(type(exc).__name__, exc)}
    quality_intent = _intent_for_tool(intent, llm_intents, ToolName.QUALITY_ENRICHMENT.value)
    local_intent = _intent_for_tool(intent, llm_intents, ToolName.LOCAL_SEARCH.value)

    summary: Dict[str, Any] = {
        "status": "ran",
        "before": before,
        "targets": targets,
        "llm_guidance": llm_guidance,
        "tool_results": [],
        "accepted": [],
        "rejected": [],
    }
    if config.get("quality_expand_pool", True):
        context = _expand_quality_candidate_pool(
            state=state,
            scorer=scorer,
            query=query,
            task=task,
            env_adapter=env_adapter,
            deadline=deadline,
            config=config,
            summary=summary,
        )
    max_passes = max(1, int(config.get("quality_passes", 2)))
    local_subrounds = max(1, int(config.get("quality_local_search_subrounds", 1)))
    base_local_neighbors = max(1, int(config.get("quality_local_search_max_neighbors", 24)))
    local_max_starts = max(1, int(config.get("quality_local_search_max_starts", 8)))
    neighbor_growth = max(1.0, float(config.get("quality_local_search_neighbor_growth", 1.25)))
    stop_local_on_stall = bool(config.get("quality_local_search_stop_on_stall", True))
    min_time_left = float(config.get("quality_min_time_left", 5.0))
    local_tool = LocalSearchTool() if config.get("quality_use_local_search", True) else None
    enrichment_tool = QualityEnrichmentTool()
    for pass_index in range(max_passes):
        accepted_before = len(summary["accepted"])
        summary.setdefault("passes", []).append({"pass": pass_index + 1, "start": _quality_score_summary(state.best_score)})
        if deadline - time.time() < min_time_left:
            summary["stopped_reason"] = "time_budget"
            break
        result = enrichment_tool.run(context, quality_intent)
        state.tool_results.append(result)
        summary["tool_results"].append(
            {
                "pass": pass_index + 1,
                "tool": result.tool_name,
                "status": result.status,
                "error": result.error,
                "candidate_count": len(result.candidates or []),
                "logs": result.logs,
            }
        )
        _score_quality_candidates(result.candidates or [], state, scorer, query, env_adapter, deadline, summary, targets, use_official_eval=config.get("use_official_eval", True))
        if _quality_targets_met(state.best_score, targets):
            summary["stopped_reason"] = "quality_targets_met"
            summary["passes"][-1]["end"] = _quality_score_summary(state.best_score)
            break

        if local_tool is not None:
            for subround in range(local_subrounds):
                if deadline - time.time() < min_time_left:
                    summary["stopped_reason"] = "time_budget"
                    break
                accepted_before_subround = len(summary["accepted"])
                sub_neighbors = max(1, int(round(base_local_neighbors * (neighbor_growth ** subround))))
                sub_intent = _intent_with_delta(
                    local_intent,
                    {
                        "max_neighbors": sub_neighbors,
                        "max_start_candidates": local_max_starts,
                        "quality_pass": pass_index + 1,
                        "quality_subround": subround + 1,
                    },
                )
                result = local_tool.run(context, sub_intent)
                state.tool_results.append(result)
                summary["tool_results"].append(
                    {
                        "pass": pass_index + 1,
                        "subround": subround + 1,
                        "tool": result.tool_name,
                        "status": result.status,
                        "error": result.error,
                        "candidate_count": len(result.candidates or []),
                        "logs": result.logs,
                    }
                )
                _score_quality_candidates(result.candidates or [], state, scorer, query, env_adapter, deadline, summary, targets, use_official_eval=config.get("use_official_eval", True))
                if _quality_targets_met(state.best_score, targets):
                    summary["stopped_reason"] = "quality_targets_met"
                    break
                if stop_local_on_stall and len(summary["accepted"]) == accepted_before_subround:
                    break
        summary["passes"][-1]["end"] = _quality_score_summary(state.best_score)
        if summary.get("stopped_reason") == "quality_targets_met":
            break
        if _quality_targets_met(state.best_score, targets):
            summary["stopped_reason"] = "quality_targets_met"
            break
        if len(summary["accepted"]) == accepted_before:
            break
        if deadline - time.time() < 4.0:
            summary["stopped_reason"] = "time_budget"
            break

    if (
        config.get("use_gurobi")
        and config.get("quality_use_milp", True)
        and (
            state.best_score
            and (
                state.best_score.dav < target_dav
                or state.best_score.ddr < target_ddr
                or (state.best_score.att >= 0 and state.best_score.att > target_att)
            )
        )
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
                "target_att_minutes": target_att,
            },
        )
        milp_intent = _intent_for_tool(milp_intent, llm_intents, ToolName.MILP_OPTIMIZE.value)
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
        _score_quality_candidates(result.candidates or [], state, scorer, query, env_adapter, deadline, summary, targets, use_official_eval=config.get("use_official_eval", True))

    final_fresh_failure = _fresh_quality_official_failure(query, state.best_plan, getattr(scorer, "lang", "en"), force=True, use_official_eval=config.get("use_official_eval", True))
    if final_fresh_failure:
        failed_summary = _quality_score_summary(state.best_score) if state.best_score else None
        fallback_fresh_failure = _fresh_quality_official_failure(query, fallback_plan, getattr(scorer, "lang", "en"), force=True, use_official_eval=config.get("use_official_eval", True))
        if not fallback_fresh_failure:
            state.rejected_candidates.append(state.best_plan)
            summary.setdefault("rejected", []).append(
                {
                    "label": state.best_plan.label if state.best_plan else None,
                    "score_tuple": list(state.best_score.score_tuple or []) if state.best_score else [],
                    "dav": state.best_score.dav if state.best_score else None,
                    "ddr": state.best_score.ddr if state.best_score else None,
                    "att": state.best_score.att if state.best_score else None,
                    "att_score": state.best_score.dimensions.get("att_score") if state.best_score and state.best_score.dimensions else None,
                    "hard_pass": False,
                    "issues": ["fresh_official_quality_failed_final"],
                    "official_errors": final_fresh_failure.get("errors"),
                }
            )
            state.best_plan = fallback_plan
            state.best_score = fallback_score
            state.failure_vector = fallback_score.failure_vector
            summary["final_reverted"] = {
                "reason": "fresh_official_quality_failed",
                "failed": failed_summary,
                "errors": final_fresh_failure.get("errors"),
                "fallback": _quality_score_summary(fallback_score),
            }
        else:
            summary["final_revert_failed"] = {
                "best_errors": final_fresh_failure.get("errors"),
                "fallback_errors": fallback_fresh_failure.get("errors"),
            }

    summary["after"] = _quality_score_summary(state.best_score) if state.best_score else before
    summary["improved"] = bool(summary["accepted"])
    return summary


def _select_visible_environment_candidate(
    query: Mapping[str, Any],
    state: LoopState,
    lang: str,
    deadline: float,
    max_candidates: int = 24,
    evaluator: Any = evaluate_visible_environment,
) -> Dict[str, Any]:
    """Keep the highest-ranked candidate passing public environment checks."""

    incumbent = state.best_plan
    summary: Dict[str, Any] = {
        "enabled": True,
        "incumbent_label": incumbent.label if incumbent else None,
        "selected_label": incumbent.label if incumbent else None,
        "recovered": False,
        "checked": [],
    }
    if incumbent is None:
        summary["status"] = "skipped_no_candidate"
        return summary

    ranked = sorted(
        (candidate for candidate in state.candidate_plans if candidate is not None),
        key=_candidate_rank,
        reverse=True,
    )
    ordered = [incumbent] + ranked
    seen = set()
    candidates: list[CandidatePlan] = []
    for candidate in ordered:
        try:
            fingerprint = json.dumps(candidate.plan_json, ensure_ascii=False, sort_keys=True, default=str)
        except Exception:
            fingerprint = "object:{}".format(id(candidate.plan_json))
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        candidates.append(candidate)
        if len(candidates) >= max(1, int(max_candidates or 1)):
            break

    for candidate in candidates:
        if time.time() >= deadline - 0.5:
            summary["status"] = "stopped_time_budget"
            return summary
        evaluation = evaluator(query, candidate.plan_json, lang=lang)
        passed = evaluation.get("schema_ok") is True and evaluation.get("commonsense_ok") is True
        summary["checked"].append(
            {
                "label": candidate.label,
                "schema_ok": evaluation.get("schema_ok"),
                "commonsense_ok": evaluation.get("commonsense_ok"),
                "errors": list(evaluation.get("error_summary") or [])[:3],
            }
        )
        candidate.metadata["visible_environment_check"] = evaluation
        if not passed:
            continue
        state.best_plan = candidate
        if candidate.score is not None:
            state.best_score = candidate.score
            state.failure_vector = candidate.score.failure_vector
        summary["selected_label"] = candidate.label
        summary["recovered"] = candidate is not incumbent
        summary["status"] = "passed"
        return summary

    summary["status"] = "no_passing_candidate"
    return summary


def _candidate_rank(candidate: CandidatePlan) -> tuple[Any, ...]:
    if candidate.score is None:
        return ()
    return as_tuple(candidate.score)


def _expand_quality_candidate_pool(
    state: LoopState,
    scorer: DeterministicScorer,
    query: Mapping[str, Any],
    task: Any,
    env_adapter: Any,
    deadline: float,
    config: Mapping[str, Any],
    summary: Dict[str, Any],
) -> ToolContext:
    context = ToolContext(task=task, pool=state.candidate_pool, state=state, env_adapter=env_adapter, deadline=deadline)
    before_counts = state.candidate_pool.counts() if state.candidate_pool else {}
    expansion_logs = []
    min_time_left = float(config.get("quality_min_time_left", 5.0))
    raw_top_k = int(config.get("quality_expand_top_k", 24))
    top_k = None if raw_top_k <= 0 else max(1, raw_top_k)
    for domain, filters in _quality_expansion_specs(config, top_k=top_k):
        if deadline - time.time() < min_time_left:
            expansion_logs.append({"domain": domain, "status": "skipped_time_budget"})
            break
        intent = RepairIntent(
            action=ActionName.EXPAND_CANDIDATES.value,
            target_type=domain,
            candidate_filter=filters,
            reason="Expand candidate pool before post-pass quality refinement.",
            priority=4,
            confidence=1.0,
            source="post_pass_quality_enrichment",
            tool_hint=ToolName.EXPAND_CANDIDATES.value,
        )
        result = ExpandCandidatesTool().run(context, intent)
        state.tool_results.append(result)
        expansion_logs.append(
            {
                "domain": domain,
                "filters": dict(filters),
                "status": result.status,
                "error": result.error,
                "logs": result.logs,
            }
        )
        summary["tool_results"].append(
            {
                "phase": "quality_pool_expansion",
                "tool": result.tool_name,
                "status": result.status,
                "error": result.error,
                "candidate_count": len(result.candidates or []),
                "logs": result.logs,
            }
        )
        if result.updated_pool is not None:
            state.candidate_pool = result.updated_pool
            context.pool = state.candidate_pool
    if state.best_plan is not None:
        state.best_score = scorer.score(query, task, state.candidate_pool, state.best_plan)
        state.failure_vector = state.best_score.failure_vector
    summary["pool_expansion"] = {
        "before_counts": before_counts,
        "after_counts": state.candidate_pool.counts() if state.candidate_pool else {},
        "logs": expansion_logs,
    }
    return context


def _quality_expansion_specs(config: Mapping[str, Any], top_k: Optional[int]) -> list[tuple[str, Dict[str, Any]]]:
    raw = str(
        config.get(
            "quality_expand_domains",
            "hotel,attraction,restaurant,intercity:train,intercity:airplane",
        )
        or ""
    )
    specs: list[tuple[str, Dict[str, Any]]] = []
    for item in raw.replace(";", ",").split(","):
        token = item.strip()
        if not token:
            continue
        if ":" in token:
            domain, mode = [part.strip() for part in token.split(":", 1)]
        else:
            domain, mode = token, ""
        filters: Dict[str, Any] = {"domain": domain, "top_k": top_k}
        if domain == "intercity" and mode:
            filters["mode"] = mode
        specs.append((domain, filters))
    return specs


def _score_quality_candidates(
    candidates: list[CandidatePlan],
    state: LoopState,
    scorer: DeterministicScorer,
    query: Mapping[str, Any],
    env_adapter: Any,
    deadline: float,
    summary: Dict[str, Any],
    targets: Optional[Mapping[str, float]] = None,
    use_official_eval: bool = True,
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
        fresh_failure = _fresh_quality_official_failure(query, candidate_to_score, getattr(scorer, "lang", "en"), use_official_eval=use_official_eval)
        if fresh_failure:
            state.rejected_candidates.append(candidate_to_score)
            summary["rejected"].append(
                {
                    "label": candidate_to_score.label,
                    "score_tuple": list(score.score_tuple or []),
                    "dav": score.dav,
                    "ddr": score.ddr,
                    "att": score.att,
                    "att_score": score.dimensions.get("att_score") if score.dimensions else None,
                    "hard_pass": False,
                    "issues": ["fresh_official_quality_failed"],
                    "official_errors": fresh_failure.get("errors"),
                }
            )
            continue
        accept_reason = _quality_accept_reason(state.best_score, candidate_to_score, targets)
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
                    "att": score.att,
                    "att_score": score.dimensions.get("att_score") if score.dimensions else None,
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
                    "att": score.att,
                    "att_score": score.dimensions.get("att_score") if score.dimensions else None,
                    "hard_pass": _score_hard_pass(score),
                    "issues": [issue.code for issue in list(score.issues or [])[:5]],
                }
            )


def _score_hard_pass(report: Optional[ScoreReport]) -> bool:
    if report is None:
        return False
    evaluation = dict(report.evaluation or {})
    official_available = bool(evaluation.get("official_available"))
    if (
        official_available
        and not (
            evaluation.get("schema_ok") is True
            and evaluation.get("commonsense_ok") is True
            and evaluation.get("hard_logic_ok") is True
        )
    ):
        return False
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


def _fresh_quality_official_failure(
    query: Mapping[str, Any],
    candidate: Optional[CandidatePlan],
    lang: str,
    force: bool = False,
    use_official_eval: bool = True,
) -> Optional[Dict[str, Any]]:
    if candidate is None:
        return {"errors": ["missing_candidate"], "evaluation": {}}
    if not use_official_eval:
        candidate.metadata["fresh_official_quality_check"] = {"status": "skipped_official_eval_disabled"}
        return None
    if not force and not _needs_fresh_quality_official_check(candidate):
        return None
    evaluation = evaluate_official(hydrate_official_query(dict(query or {}), lang=lang), candidate.plan_json, lang=lang)
    if _official_evaluation_all_clear(evaluation):
        candidate.metadata["fresh_official_quality_check"] = {
            "schema_ok": evaluation.get("schema_ok"),
            "commonsense_ok": evaluation.get("commonsense_ok"),
            "hard_logic_ok": evaluation.get("hard_logic_ok"),
        }
        return None
    candidate.metadata["fresh_official_quality_check"] = evaluation
    return {"errors": _official_failure_columns(evaluation), "evaluation": evaluation}


def _needs_fresh_quality_official_check(candidate: CandidatePlan) -> bool:
    return bool(candidate.metadata.get("skip_engine_final_repair") or candidate.source == ToolName.LOCAL_SEARCH.value)


def _official_evaluation_all_clear(evaluation: Mapping[str, Any]) -> bool:
    if evaluation.get("official_available") is False:
        return False
    if evaluation.get("schema_ok") is not True:
        return False
    if evaluation.get("commonsense_ok") is not True:
        return False
    hard_logic = evaluation.get("hard_logic_ok")
    return hard_logic is True or hard_logic is None


def _official_failure_columns(evaluation: Mapping[str, Any]) -> list[str]:
    errors = []
    for key in ("schema_ok", "commonsense_ok", "hard_logic_ok"):
        if evaluation.get(key) is False:
            errors.append(key)
    table = dict(evaluation.get("commonsense_table") or {})
    for column, value in table.items():
        if column == "data_id":
            continue
        try:
            if int(float(value)) > 0:
                errors.append(str(column))
        except (TypeError, ValueError):
            continue
    for item in evaluation.get("error_summary") or []:
        if isinstance(item, Mapping):
            for values in item.values():
                if isinstance(values, list):
                    errors.extend(str(value) for value in values)
                elif values:
                    errors.append(str(values))
    return sorted(set(errors))


def _quality_accept_reason(current_score: Optional[ScoreReport], candidate: CandidatePlan, targets: Optional[Mapping[str, float]] = None) -> str:
    candidate_score = candidate.score
    if not _score_hard_pass(candidate_score):
        return ""
    if current_score is None:
        return "no_incumbent"
    current_dav = float(current_score.dav or 0.0)
    current_ddr = float(current_score.ddr or 0.0)
    candidate_dav = float(candidate_score.dav or 0.0)
    candidate_ddr = float(candidate_score.ddr or 0.0)
    current_att = float(current_score.att if current_score.att is not None else 120.0)
    candidate_att = float(candidate_score.att if candidate_score.att is not None else 120.0)
    current_att_score = _att_score(current_att)
    candidate_att_score = _att_score(candidate_att)
    current_quality = _weighted_quality(current_dav, current_ddr, current_att_score)
    candidate_quality = _weighted_quality(candidate_dav, candidate_ddr, candidate_att_score)
    target_dav = float((targets or {}).get("dav", 1.0))
    target_ddr = float((targets or {}).get("ddr", 1.0))
    target_att = float((targets or {}).get("att_minutes", 15.0))
    current_gap = _quality_target_gap(current_dav, current_ddr, current_att, target_dav, target_ddr, target_att)
    candidate_gap = _quality_target_gap(candidate_dav, candidate_ddr, candidate_att, target_dav, target_ddr, target_att)
    ddr_gain = candidate_ddr - current_ddr
    dav_drop = current_dav - candidate_dav
    if candidate_gap < current_gap - 0.02 and candidate_quality >= current_quality - 0.03:
        return "preference_target_gap"
    if candidate_att_score > current_att_score + 0.04 and candidate_dav >= current_dav - 0.03 and candidate_ddr >= current_ddr - 0.03:
        return "att_score"
    if ddr_gain > 0.08 and dav_drop <= max(0.12, ddr_gain * 0.75) and candidate_att <= current_att + 20.0:
        return "ddr_gap"
    if candidate_quality < current_quality - 1e-9:
        return ""
    if should_accept(CandidatePlan(label="incumbent", plan={"itinerary": [{"activities": [1]}]}, score=current_score), candidate):
        return "score_tuple"
    if candidate_quality <= current_quality + 1e-9:
        return ""
    if candidate_att > current_att + 20.0 and candidate_quality < current_quality + 0.08:
        return ""
    return "preference_sum"


def _quality_score_summary(report: ScoreReport) -> Dict[str, Any]:
    dimensions = dict(report.dimensions or {})
    att = float(report.att if report.att is not None else dimensions.get("att", 120.0))
    att_score = float(dimensions.get("att_score", _att_score(att)))
    return {
        "dav": float(report.dav or 0.0),
        "ddr": float(report.ddr or 0.0),
        "att": att,
        "att_score": att_score,
        "avg_attractions_per_day": float(dimensions.get("avg_attractions_per_day", float(report.dav or 0.0) * 4.0)),
        "avg_meals_per_day": float(dimensions.get("avg_dining_per_day", float(report.ddr or 0.0) * 3.0)),
        "preference_total": float(dimensions.get("preference_total", _weighted_quality(float(report.dav or 0.0), float(report.ddr or 0.0), att_score))),
        "total_cost": float(report.total_cost or 0.0),
        "score_tuple": list(report.score_tuple or []),
    }


def _att_score(avg_transport_minutes: float) -> float:
    score = (-1.0 / 105.0) * float(avg_transport_minutes or 0.0) + (8.0 / 7.0)
    return max(0.0, min(1.0, score))


def _quality_target_gap(dav: float, ddr: float, att_minutes: float, target_dav: float, target_ddr: float, target_att: float) -> float:
    att_gap = 0.0 if att_minutes < 0 else max(0.0, float(att_minutes) - float(target_att)) / 105.0
    return (
        _quality_weight("DDR") * max(0.0, float(target_ddr) - float(ddr))
        + _quality_weight("DAV") * max(0.0, float(target_dav) - float(dav))
        + _quality_weight("ATT") * att_gap
    )


def _weighted_quality(dav: float, ddr: float, att_score: float) -> float:
    return (
        _quality_weight("DDR") * float(ddr or 0.0)
        + _quality_weight("DAV") * float(dav or 0.0)
        + _quality_weight("ATT") * float(att_score or 0.0)
    )


def _quality_weight(name: str) -> float:
    defaults = {"DDR": 2.2, "DAV": 1.25, "ATT": 1.0}
    try:
        return float(os.environ.get("TPC_V2_SCORE_WEIGHT_{}".format(name), defaults[name]))
    except (TypeError, ValueError, KeyError):
        return float(defaults.get(name, 1.0))


def _quality_targets_met(report: Optional[ScoreReport], targets: Mapping[str, float]) -> bool:
    if report is None:
        return False
    att = float(report.att if report.att is not None else 120.0)
    return (
        float(report.dav or 0.0) >= float(targets.get("dav", 1.0))
        and float(report.ddr or 0.0) >= float(targets.get("ddr", 1.0))
        and (att < 0 or att <= float(targets.get("att_minutes", 15.0)))
    )


def _quality_only_intents(intents: list[RepairIntent]) -> list[RepairIntent]:
    allowed_hints = {
        ToolName.QUALITY_ENRICHMENT.value,
        ToolName.LOCAL_SEARCH.value,
        ToolName.MILP_OPTIMIZE.value,
        ToolName.MILP.value,
        "milp",
    }
    result = []
    for intent in intents or []:
        if intent.action == ActionName.IMPROVE_DAV_DDR.value or str(intent.tool_hint or "") in allowed_hints:
            result.append(intent)
    return result


def _intent_for_tool(default_intent: RepairIntent, intents: list[RepairIntent], tool_name: str) -> RepairIntent:
    aliases = {tool_name}
    if tool_name == ToolName.MILP_OPTIMIZE.value:
        aliases.update({ToolName.MILP.value, "milp"})
    selected = None
    for intent in _quality_only_intents(intents):
        if str(intent.tool_hint or "") in aliases:
            selected = intent
            break
        if tool_name == ToolName.QUALITY_ENRICHMENT.value and intent.action == ActionName.IMPROVE_DAV_DDR.value:
            selected = intent
            break
    if selected is None:
        return default_intent
    merged = default_intent.to_dict()
    selected_dict = selected.to_dict()
    for key in ("candidate_filter", "local_edit"):
        if selected_dict.get(key):
            merged[key] = selected_dict[key]
    merged_delta = dict(merged.get("constraint_delta") or {})
    merged_delta.update(dict(selected_dict.get("constraint_delta") or {}))
    merged["constraint_delta"] = merged_delta
    merged["reason"] = selected.reason or default_intent.reason
    merged["source"] = "llm_quality_guided"
    merged["tool_hint"] = tool_name
    return RepairIntent.from_dict(merged)


def _intent_with_delta(intent: RepairIntent, delta: Mapping[str, Any]) -> RepairIntent:
    merged = intent.to_dict()
    merged_delta = dict(merged.get("constraint_delta") or {})
    merged_delta.update(dict(delta or {}))
    merged["constraint_delta"] = merged_delta
    return RepairIntent.from_dict(merged)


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
        "enable_llm_parser_audit": _env_bool(
            "TPC_V2_ENABLE_LLM_PARSER_AUDIT",
            values.get(
                "enable_llm_parser_audit",
                _env_bool("TPC_V2_ENABLE_LLM_CRITIC", values.get("enable_llm_critic", False))
                or _env_bool("TPC_V2_ENABLE_LLM_DIRECTOR", values.get("enable_llm_director", False)),
            ),
        ),
        "llm_parser_audit_merge_confidence": float(values.get("llm_parser_audit_merge_confidence", os.environ.get("TPC_V2_LLM_PARSER_AUDIT_MERGE_CONFIDENCE", 0.82))),
        "llm_parser_audit_block_confidence": float(values.get("llm_parser_audit_block_confidence", os.environ.get("TPC_V2_LLM_PARSER_AUDIT_BLOCK_CONFIDENCE", 0.55))),
        "use_gurobi": _env_bool("TPC_V2_USE_GUROBI", values.get("use_gurobi", False)),
        "enable_quality_enrichment": _env_bool("TPC_V2_ENABLE_QUALITY_ENRICHMENT", values.get("enable_quality_enrichment", True)),
        "quality_target_dav": float(values.get("quality_target_dav", os.environ.get("TPC_V2_QUALITY_TARGET_DAV", 1.0))),
        "quality_target_ddr": float(values.get("quality_target_ddr", os.environ.get("TPC_V2_QUALITY_TARGET_DDR", 1.0))),
        "quality_target_att_minutes": float(values.get("quality_target_att_minutes", os.environ.get("TPC_V2_QUALITY_TARGET_ATT_MINUTES", 15.0))),
        "quality_target_meals_per_day": int(values.get("quality_target_meals_per_day", os.environ.get("TPC_V2_QUALITY_TARGET_MEALS_PER_DAY", 3))),
        "quality_target_attractions_per_day": int(values.get("quality_target_attractions_per_day", os.environ.get("TPC_V2_QUALITY_TARGET_ATTRACTIONS_PER_DAY", 4))),
        "quality_use_local_search": _env_bool("TPC_V2_QUALITY_USE_LOCAL_SEARCH", values.get("quality_use_local_search", True)),
        "quality_local_search_max_neighbors": int(values.get("quality_local_search_max_neighbors", os.environ.get("TPC_V2_QUALITY_LOCAL_SEARCH_MAX_NEIGHBORS", 24))),
        "quality_local_search_max_starts": int(values.get("quality_local_search_max_starts", os.environ.get("TPC_V2_QUALITY_LOCAL_SEARCH_MAX_STARTS", 8))),
        "quality_local_search_subrounds": int(values.get("quality_local_search_subrounds", os.environ.get("TPC_V2_QUALITY_LOCAL_SEARCH_SUBROUNDS", 1))),
        "quality_local_search_neighbor_growth": float(values.get("quality_local_search_neighbor_growth", os.environ.get("TPC_V2_QUALITY_LOCAL_SEARCH_NEIGHBOR_GROWTH", 1.25))),
        "quality_local_search_stop_on_stall": _env_bool("TPC_V2_QUALITY_LOCAL_SEARCH_STOP_ON_STALL", values.get("quality_local_search_stop_on_stall", True)),
        "quality_passes": int(values.get("quality_passes", os.environ.get("TPC_V2_QUALITY_PASSES", 2))),
        "quality_use_llm_director": _env_bool("TPC_V2_QUALITY_USE_LLM_DIRECTOR", values.get("quality_use_llm_director", False)),
        "quality_use_milp": _env_bool("TPC_V2_QUALITY_USE_MILP", values.get("quality_use_milp", True)),
        "use_official_eval": _env_bool("TPC_V2_USE_OFFICIAL_EVAL", values.get("use_official_eval", True)),
        "enable_visible_environment_gate": _env_bool(
            "TPC_V2_ENABLE_VISIBLE_ENV_GATE",
            values.get("enable_visible_environment_gate", True),
        ),
        "visible_environment_gate_max_candidates": int(
            values.get(
                "visible_environment_gate_max_candidates",
                os.environ.get("TPC_V2_VISIBLE_ENV_GATE_MAX_CANDIDATES", 24),
            )
        ),
        "quality_expand_pool": _env_bool("TPC_V2_QUALITY_EXPAND_POOL", values.get("quality_expand_pool", True)),
        "quality_expand_top_k": int(values.get("quality_expand_top_k", os.environ.get("TPC_V2_QUALITY_EXPAND_TOP_K", 24))),
        "quality_expand_domains": values.get(
            "quality_expand_domains",
            os.environ.get("TPC_V2_QUALITY_EXPAND_DOMAINS", "hotel,attraction,restaurant,intercity:train,intercity:airplane"),
        ),
        "quality_min_time_left": float(values.get("quality_min_time_left", os.environ.get("TPC_V2_QUALITY_MIN_TIME_LEFT", 5.0))),
        "quality_milp_min_time_left": float(values.get("quality_milp_min_time_left", os.environ.get("TPC_V2_QUALITY_MILP_MIN_TIME_LEFT", 12.0))),
        "quality_milp_time_limit": int(values.get("quality_milp_time_limit", os.environ.get("TPC_V2_QUALITY_MILP_TIME_LIMIT", 8))),
        "warm_start_results": _env_bool("TPC_V2_WARM_START_RESULTS", values.get("warm_start_results", False)),
        "warm_start_results_dir": values.get("warm_start_results_dir", os.environ.get("TPC_V2_WARM_START_RESULTS_DIR", "")),
        "warm_start_prefer": _env_bool("TPC_V2_WARM_START_PREFER", values.get("warm_start_prefer", True)),
        "warm_start_final_repair": _env_bool("TPC_V2_WARM_START_FINAL_REPAIR", values.get("warm_start_final_repair", False)),
        "warm_start_max_candidates": int(values.get("warm_start_max_candidates", os.environ.get("TPC_V2_WARM_START_MAX_CANDIDATES", 1))),
        "log_level": values.get("log_level", os.environ.get("TPC_V2_LOG_LEVEL", "INFO")),
        "enable_llm_edit": _env_bool("TPC_V2_ENABLE_LLM_EDIT", values.get("enable_llm_edit", False)),
        "llm_edit_rounds": int(values.get("llm_edit_rounds", os.environ.get("TPC_V2_LLM_EDIT_ROUNDS", 5))),
        "llm_edit_max_tokens": int(values.get("llm_edit_max_tokens", os.environ.get("TPC_V2_LLM_EDIT_MAX_TOKENS", 3000))),
        "llm_edit_timeout": float(values.get("llm_edit_timeout", os.environ.get("TPC_V2_LLM_EDIT_TIMEOUT", 45.0))),
    }


def _trace_enabled() -> bool:
    return str(os.environ.get("TPC_V2_TRACE_LLM_SUPERVISION", "")).strip().casefold() in {"1", "true", "yes", "y", "on"}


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
