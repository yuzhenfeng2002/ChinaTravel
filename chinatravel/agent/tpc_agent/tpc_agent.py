import json
import math
import os
import sys
import time
import traceback
import contextlib
import io
from dataclasses import asdict, is_dataclass
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional

import numpy as np

sys.path.append("./../../../")
project_root_path = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

if project_root_path not in sys.path:
    sys.path.insert(0, project_root_path)


from agent.base import BaseAgent


class TPCAgent(BaseAgent):
    def __init__(self, **kwargs):
        super().__init__(name="TPC", **kwargs)
        self.total_time_limit = float(kwargs.get("timeout", kwargs.get("time_limit", 300)))

    def run(self, query, prob_idx, oralce_translation=False):
        oracle_translation = oralce_translation
        if _env_truthy("TPC_V2_ENABLE", False):
            try:
                from .or_loop.loop.engine import TPCV2Engine

                v2_success, v2_plan = TPCV2Engine(
                    lang=self.lang,
                    backbone_llm=self.backbone_llm,
                    total_timeout=self.total_time_limit,
                    log_dir=self.log_dir,
                ).run(query, prob_idx=prob_idx, oracle_translation=oracle_translation)
                if v2_success and self._validate_plan(v2_plan).get("has_activity"):
                    return True, v2_plan
                self._write_or_loop_error_log(
                    query,
                    prob_idx,
                    {
                        "status": "v2_empty_or_unsuccessful",
                        "success": bool(v2_success),
                        "validation": self._validate_plan(v2_plan),
                        "plan_error": v2_plan.get("error") if isinstance(v2_plan, Mapping) else None,
                    },
                )
            except Exception as exc:
                self._write_or_loop_error_log(
                    query,
                    prob_idx,
                    {
                        "status": "v2_exception_fallback_to_or_bridge",
                        "error": _exception_payload(exc),
                    },
                )

        self.reset_clock()
        task = None
        uid = _query_uid(query, prob_idx)
        planning_query = _without_oracle_fields(query) if not oracle_translation else query
        time_budget = _TimeBudgetManager(
            self.start_clock,
            _total_timeout_seconds(planning_query, self.total_time_limit),
        )
        log_payload: Dict[str, Any] = {
            "uid": uid,
            "prob_idx": prob_idx,
            "oracle_translation": bool(oracle_translation),
            "status": "started",
            "time_budget": time_budget.to_dict(),
        }
        stage_times: Dict[str, float] = {}

        try:
            try:
                from .or_bridge import (
                    CandidateGenerator,
                    EnvAdapter,
                    GreedyPlanner,
                    HAS_GUROBI,
                    LocalSearchEngine,
                    MilpPlanner,
                    PortfolioRefinementEngine,
                    RepairEngine,
                    build_plan_json,
                    env_bool,
                    env_int,
                    evaluate_one,
                    parse_query,
                    score_proxy,
                )
                from .or_bridge.repair import inspect_plan
            except Exception as exc:
                plan = self._minimal_fallback_plan(planning_query, prob_idx, error=exc)
                plan["elapsed_time(sec)"] = time.time() - self.start_clock
                log_payload.update(
                    {
                        "status": "catastrophic_import_failure",
                        "error": _exception_payload(exc),
                        "plan_validation": self._validate_plan(plan),
                    }
                )
                self._write_or_bridge_log(uid, log_payload)
                return False, plan

            enable_refinement = env_bool("TPC_ENABLE_REFINEMENT", False)
            enable_llm_critic = env_bool("TPC_ENABLE_LLM_CRITIC", False)
            enable_deterministic_intents = env_bool("TPC_ENABLE_DETERMINISTIC_INTENTS", False)
            enable_stochastic = env_bool("TPC_ENABLE_STOCHASTIC_LOCAL_SEARCH", True)
            use_gurobi = bool(HAS_GUROBI and env_bool("TPC_USE_GUROBI", bool(HAS_GUROBI)))
            refinement_rounds = max(0, env_int("TPC_REFINEMENT_ROUNDS", 2))
            refinement_top_k = max(1, env_int("TPC_REFINEMENT_TOP_K", 4))
            random_seed = env_int("TPC_RANDOM_SEED", 0)
            feature_flags = {
                "TPC_ENABLE_REFINEMENT": enable_refinement,
                "TPC_ENABLE_LLM_CRITIC": enable_llm_critic,
                "TPC_ENABLE_DETERMINISTIC_INTENTS": enable_deterministic_intents,
                "TPC_ENABLE_STOCHASTIC_LOCAL_SEARCH": enable_stochastic,
                "TPC_USE_GUROBI": use_gurobi,
                "TPC_REFINEMENT_ROUNDS": refinement_rounds,
                "TPC_REFINEMENT_TOP_K": refinement_top_k,
                "TPC_RANDOM_SEED": random_seed,
                "HAS_GUROBI": bool(HAS_GUROBI),
            }
            log_payload["feature_flags"] = feature_flags

            stage_started = time.time()
            task = parse_query(planning_query, backbone_llm=self.backbone_llm)
            if not task.uid:
                task.uid = uid
            uid = task.uid or uid
            log_payload["uid"] = uid
            log_payload["parsed_ir"] = task.to_dict()

            adapter = EnvAdapter(lang=self.lang)
            pool = CandidateGenerator(adapter).generate(task)
            log_payload["candidate_counts"] = _candidate_counts(pool)
            stage_times["parse_candidates"] = time.time() - stage_started

            stage_started = time.time()
            planner = GreedyPlanner()
            draft = planner.plan(task, pool)
            draft_report = inspect_plan(draft, task)

            plan = build_plan_json(task, draft, env_adapter=adapter)
            evaluator_before = evaluate_one(planning_query, plan, lang=self.lang)

            repair_report = RepairEngine(env_adapter=adapter, lang=self.lang).repair(
                plan,
                task,
                pool,
                max_rounds=5,
            )
            repaired_plan = repair_report.metadata.get("plan_json") if repair_report.metadata else None
            if isinstance(repaired_plan, Mapping):
                plan = dict(repaired_plan)

            evaluator_after = evaluate_one(planning_query, plan, lang=self.lang)
            planner_choice = "greedy"
            milp_log: Dict[str, Any] = {
                "available": bool(HAS_GUROBI),
                "enabled": bool(use_gurobi),
                "status": "skipped_no_gurobi" if not HAS_GUROBI else "skipped_disabled",
            }
            candidate_plans: List[Dict[str, Any]] = [
                {
                    "label": "greedy",
                    "source": "greedy",
                    "plan": dict(plan),
                    "metadata": {"repair_changes": list(repair_report.changes or [])},
                }
            ]
            stage_times["greedy_repair"] = time.time() - stage_started

            if use_gurobi:
                milp_log["status"] = "started"
                try:
                    milp_time_limit = min(20.0, time_budget.stage_time_left("milp"))
                    if milp_time_limit < 2.0:
                        milp_log["status"] = "skipped_time_budget"
                        raise _SkipMilpSearch("insufficient MILP time budget")
                    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                        milp_draft = MilpPlanner(time_limit=max(1, int(milp_time_limit)), mip_gap=0.05, threads=1).solve(
                            task,
                            pool,
                            template_set=None,
                        )
                    if milp_draft is None:
                        milp_log["status"] = "no_solution"
                    else:
                        milp_draft_report = inspect_plan(milp_draft, task)
                        milp_plan = build_plan_json(task, milp_draft, env_adapter=adapter)
                        milp_evaluator_before = evaluate_one(planning_query, milp_plan, lang=self.lang)
                        milp_repair_report = RepairEngine(env_adapter=adapter, lang=self.lang).repair(
                            milp_plan,
                            task,
                            pool,
                            max_rounds=5,
                        )
                        milp_repaired_plan = (
                            milp_repair_report.metadata.get("plan_json")
                            if milp_repair_report.metadata
                            else None
                        )
                        if isinstance(milp_repaired_plan, Mapping):
                            milp_plan = dict(milp_repaired_plan)
                        milp_evaluator_after = evaluate_one(planning_query, milp_plan, lang=self.lang)
                        candidate_plans.append(
                            {
                                "label": "milp",
                                "source": "milp",
                                "plan": dict(milp_plan),
                                "metadata": {
                                    "repair_changes": list(milp_repair_report.changes or []),
                                },
                            }
                        )

                        greedy_score = score_proxy(planning_query, plan)
                        milp_score = score_proxy(planning_query, milp_plan)
                        milp_log.update(
                            {
                                "status": "solved",
                                "draft": milp_draft.to_dict(),
                                "evaluator_before_repair": milp_evaluator_before,
                                "evaluator_after_repair": milp_evaluator_after,
                                "repair_reports": [
                                    milp_draft_report.to_dict(),
                                    milp_repair_report.to_dict(),
                                ],
                                "greedy_score_proxy": greedy_score,
                                "milp_score_proxy": milp_score,
                            }
                        )
                        if milp_score > greedy_score:
                            plan = milp_plan
                            draft = milp_draft
                            draft_report = milp_draft_report
                            repair_report = milp_repair_report
                            evaluator_before = milp_evaluator_before
                            evaluator_after = milp_evaluator_after
                            planner_choice = "milp"
                            milp_log["selected"] = True
                        else:
                            milp_log["selected"] = False
                except _SkipMilpSearch:
                    pass
                except Exception as exc:
                    milp_log.update(
                        {
                            "status": "error",
                            "error": _exception_payload(exc),
                        }
                    )

            local_search_log: Dict[str, Any] = {"status": "skipped_time_budget"}
            if time_budget.stage_time_left("repair_search") > 3.0:
                stage_started = time.time()
                try:
                    pre_search_score = score_proxy(planning_query, plan)
                    max_neighbors = 12 if _query_has_hard_logic(planning_query) else 24
                    search_result = LocalSearchEngine(env_adapter=adapter, lang=self.lang, seed=0).search(
                        planning_query if isinstance(planning_query, Mapping) else {},
                        candidate_plans,
                        task,
                        pool,
                        max_neighbors=max_neighbors,
                        deadline=time_budget.stage_deadline("repair_search"),
                    )
                    local_search_log = search_result.to_dict()
                    local_search_log["status"] = "completed"
                    local_search_log["pre_search_score"] = list(pre_search_score)
                    candidate_plans.append(
                        {
                            "label": "local_search",
                            "source": "local_search",
                            "plan": dict(search_result.plan),
                            "metadata": {
                                "score": list(search_result.score),
                                "evaluated_candidates": search_result.evaluated_candidates,
                            },
                        }
                    )
                    if search_result.score > pre_search_score:
                        plan = dict(search_result.plan)
                        evaluator_after = search_result.best_evaluation or evaluate_one(planning_query, plan, lang=self.lang)
                        planner_choice = "local_search"
                        local_search_log["selected"] = True
                    else:
                        local_search_log["selected"] = False
                    stage_times["repair_search"] = time.time() - stage_started
                except Exception as exc:
                    local_search_log = {
                        "status": "error",
                        "error": _exception_payload(exc),
                    }
                    stage_times["repair_search"] = time.time() - stage_started

            refinement_log: Dict[str, Any] = {
                "enabled": bool(enable_refinement),
                "status": "disabled",
                "rounds_completed": 0,
                "candidates_considered": len(candidate_plans),
                "selected_label": None,
                "best_score": None,
                "llm_critic_status": [],
                "intents": [],
                "used_milp_count": 0,
                "used_local_count": 0,
                "used_stochastic_count": 0,
                "errors": [],
            }
            if enable_refinement:
                stage_started = time.time()
                refinement_log["status"] = "started"
                try:
                    if time_budget.stage_time_left("repair_search") <= 4.0:
                        refinement_log["status"] = "skipped_time_budget"
                    else:
                        candidate_plans.append(
                            {
                                "label": "pre_refinement_current",
                                "source": planner_choice,
                                "plan": dict(plan),
                                "metadata": {"planner_choice": planner_choice},
                            }
                        )
                        refinement = PortfolioRefinementEngine(
                            env_adapter=adapter,
                            lang=self.lang,
                            backbone_llm=self.backbone_llm,
                            use_gurobi=use_gurobi,
                            has_gurobi=HAS_GUROBI,
                            enable_llm_critic=enable_llm_critic,
                            enable_deterministic_intents=enable_deterministic_intents,
                            enable_stochastic=enable_stochastic,
                            seed=random_seed,
                        ).refine(
                            planning_query if isinstance(planning_query, Mapping) else {},
                            task,
                            pool,
                            candidate_plans,
                            deadline=time_budget.stage_deadline("repair_search"),
                            max_rounds=refinement_rounds,
                            top_k=refinement_top_k,
                        )
                        plan = dict(refinement.plan)
                        evaluator_after = refinement.evaluation or evaluate_one(
                            planning_query,
                            plan,
                            lang=self.lang,
                        )
                        planner_choice = "refinement:{}".format(refinement.selected_label)
                        refinement_log.update(
                            {
                                "status": "completed",
                                "rounds_completed": refinement.rounds_completed,
                                "candidates_considered": refinement.candidates_considered,
                                "selected_label": refinement.selected_label,
                                "best_score": list(refinement.score or []),
                            }
                        )
                        if isinstance(refinement.logs, Mapping):
                            refinement_log.update(_json_safe(refinement.logs))
                except Exception as exc:
                    refinement_log.update(
                        {
                            "status": "error",
                            "errors": refinement_log.get("errors", [])
                            + [_exception_payload(exc)],
                        }
                    )
                stage_times["refinement"] = time.time() - stage_started

            final_repair_report = None
            try:
                final_repair_report = RepairEngine(env_adapter=adapter, lang=self.lang).repair(
                    plan,
                    task,
                    pool,
                    max_rounds=3,
                )
                final_repaired_plan = (
                    final_repair_report.metadata.get("plan_json")
                    if final_repair_report.metadata
                    else None
                )
                if isinstance(final_repaired_plan, Mapping):
                    plan = dict(final_repaired_plan)
                    if final_repair_report.changes:
                        evaluator_after = evaluate_one(planning_query, plan, lang=self.lang)
            except Exception as exc:
                final_repair_report = {
                    "feasible": False,
                    "issues": ["final_repair_error"],
                    "error": _exception_payload(exc),
                }

            validation = self._validate_plan(plan)
            if not validation["has_activity"]:
                fallback = self._minimal_fallback_plan(
                    planning_query,
                    prob_idx,
                    task=task,
                    error="or_bridge produced an empty itinerary",
                )
                plan = fallback
                validation = self._validate_plan(plan)
                repair_report.issues.append("empty_itinerary_replaced_with_minimal_fallback")
                evaluator_after = evaluate_one(planning_query, plan, lang=self.lang)

            plan["elapsed_time(sec)"] = time.time() - self.start_clock
            log_payload.update(
                {
                    "status": "ok",
                    "selected_candidates": draft.selected,
                    "draft": draft.to_dict(),
                    "evaluator_before_repair": evaluator_before,
                    "evaluator_after_repair": evaluator_after,
                    "repair_reports": [
                        draft_report.to_dict(),
                        repair_report.to_dict(),
                        _report_payload(final_repair_report),
                    ],
                    "planner_choice": planner_choice,
                    "milp": milp_log,
                    "local_search": local_search_log,
                    "refinement": refinement_log,
                    "plan_validation": validation,
                    "stage_times": stage_times,
                    "elapsed_time(sec)": plan["elapsed_time(sec)"],
                }
            )
            self._write_or_bridge_log(uid, log_payload)
            return True, plan

        except Exception as exc:
            plan = self._minimal_fallback_plan(planning_query, prob_idx, task=task, error=exc)
            plan["elapsed_time(sec)"] = time.time() - self.start_clock
            log_payload.update(
                {
                    "status": "fallback_after_exception",
                    "parsed_ir": task.to_dict() if task is not None else None,
                    "error": _exception_payload(exc),
                    "repair_reports": [
                        {
                            "feasible": False,
                            "issues": ["exception_replaced_with_minimal_fallback"],
                            "changes": ["minimal_fallback_plan_created"],
                        }
                    ],
                    "plan_validation": self._validate_plan(plan),
                    "elapsed_time(sec)": plan["elapsed_time(sec)"],
                }
            )
            self._write_or_bridge_log(uid, log_payload)
            return True, plan

    def _minimal_fallback_plan(
        self,
        query: Any,
        prob_idx: Any,
        task: Optional[Any] = None,
        error: Optional[Any] = None,
    ) -> Dict[str, Any]:
        query_dict = query if isinstance(query, Mapping) else {}
        people = _safe_int(
            getattr(task, "people_number", None) if task is not None else query_dict.get("people_number"),
            1,
        )
        days = max(
            1,
            _safe_int(getattr(task, "days", None) if task is not None else query_dict.get("days"), 1),
        )
        start_city = _clean(
            getattr(task, "start_city", None) if task is not None else query_dict.get("start_city", "")
        )
        target_city = _clean(
            getattr(task, "target_city", None) if task is not None else query_dict.get("target_city", "")
        )
        if not target_city:
            target_city = start_city or "Unknown"

        itinerary = [{"day": day, "activities": []} for day in range(1, days + 1)]

        if start_city and target_city and start_city != target_city:
            itinerary[0]["activities"].append(
                _fallback_train(
                    "OR_BRIDGE_FALLBACK_OUTBOUND",
                    start_city,
                    target_city,
                    "08:00",
                    "10:00",
                    people,
                )
            )
            if days > 1:
                itinerary[-1]["activities"].append(
                    _fallback_train(
                        "OR_BRIDGE_FALLBACK_RETURN",
                        target_city,
                        start_city,
                        "19:00",
                        "21:00",
                        people,
                    )
                )

        nights = max(1 if not any(day["activities"] for day in itinerary) else 0, days - 1)
        for day_index in range(nights):
            if day_index >= len(itinerary):
                break
            itinerary[day_index]["activities"].append(
                _fallback_accommodation(target_city, people, "21:00", "23:00")
            )

        if not any(day["activities"] for day in itinerary):
            itinerary[0]["activities"].append(
                _fallback_accommodation(target_city, people, "21:00", "23:00")
            )

        plan = {
            "people_number": people,
            "start_city": start_city,
            "target_city": target_city,
            "itinerary": itinerary,
        }
        if error is not None:
            plan["or_bridge_error"] = str(error)
        if prob_idx is not None:
            plan["uid"] = str(prob_idx)
        return plan

    def _validate_plan(self, plan: Any) -> Dict[str, Any]:
        issues = []
        if not isinstance(plan, Mapping):
            return {"ok": False, "has_activity": False, "issues": ["plan_not_mapping"]}

        for key in ("people_number", "start_city", "target_city", "itinerary"):
            if key not in plan:
                issues.append("missing_{}".format(key))

        itinerary = plan.get("itinerary")
        has_activity = False
        if not isinstance(itinerary, list) or not itinerary:
            issues.append("empty_itinerary")
        else:
            for day_index, day in enumerate(itinerary, start=1):
                if not isinstance(day, Mapping):
                    issues.append("day_{}_not_mapping".format(day_index))
                    continue
                activities = day.get("activities")
                if not isinstance(activities, list):
                    issues.append("day_{}_activities_not_list".format(day_index))
                    continue
                if activities:
                    has_activity = True
                for activity_index, activity in enumerate(activities, start=1):
                    for key in ("type", "start_time", "end_time", "price", "cost", "transports"):
                        if not isinstance(activity, Mapping) or key not in activity:
                            issues.append(
                                "day_{}_activity_{}_missing_{}".format(
                                    day_index, activity_index, key
                                )
                            )
                    if isinstance(activity, Mapping) and not isinstance(activity.get("transports"), list):
                        issues.append(
                            "day_{}_activity_{}_transports_not_list".format(day_index, activity_index)
                        )

        if not has_activity:
            issues.append("no_activities")
        return {"ok": not issues, "has_activity": has_activity, "issues": issues[:50]}

    def _write_or_bridge_log(self, uid: str, payload: Mapping[str, Any]) -> None:
        try:
            log_dir = os.path.join(self.log_dir, "or_bridge")
            os.makedirs(log_dir, exist_ok=True)
            log_path = os.path.join(log_dir, "{}.json".format(uid or "unknown"))
            with open(log_path, "w", encoding="utf-8") as dump_f:
                json.dump(_json_safe(payload), dump_f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def _write_or_loop_error_log(self, query: Any, prob_idx: Any, payload: Mapping[str, Any]) -> None:
        try:
            uid = _query_uid(query, prob_idx)
            log_dir = os.path.join(self.log_dir, "or_loop")
            os.makedirs(log_dir, exist_ok=True)
            log_path = os.path.join(log_dir, "{}.fallback.json".format(uid or "unknown"))
            body = {
                "uid": uid,
                "planner_version": "or_loop_v2",
                "fallback_to_or_bridge": True,
            }
            body.update(_json_safe(payload))
            with open(log_path, "w", encoding="utf-8") as dump_f:
                json.dump(_json_safe(body), dump_f, ensure_ascii=False, indent=2)
        except Exception:
            pass


def _candidate_counts(pool: Any) -> Dict[str, int]:
    return {
        "intercity": len(getattr(pool, "intercity_options", []) or []),
        "hotels": len(getattr(pool, "hotel_options", []) or []),
        "attractions": len(getattr(pool, "attraction_options", []) or []),
        "restaurants": len(getattr(pool, "restaurant_options", []) or []),
        "innercity": len(getattr(pool, "innercity_options", []) or []),
    }


class _SkipMilpSearch(Exception):
    pass


def _env_truthy(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    return str(value).strip().casefold() in {"1", "true", "yes", "y", "on"}


class _TimeBudgetManager:
    _CUMULATIVE = {
        "parse_candidates": 0.20,
        "greedy": 0.40,
        "milp": 0.70,
        "repair_search": 1.00,
    }

    def __init__(self, start_time: float, total_seconds: float):
        self.start_time = float(start_time)
        self.total_seconds = max(1.0, float(total_seconds or 300.0))

    def stage_deadline(self, stage: str) -> float:
        fraction = self._CUMULATIVE.get(stage, 1.0)
        return self.start_time + self.total_seconds * fraction

    def stage_time_left(self, stage: str) -> float:
        return max(0.0, self.stage_deadline(stage) - time.time())

    def total_time_left(self) -> float:
        return max(0.0, self.start_time + self.total_seconds - time.time())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_seconds": self.total_seconds,
            "fractions": {
                "parse_candidates": 0.20,
                "greedy": 0.20,
                "milp": 0.30,
                "repair_search": 0.30,
            },
        }


def _total_timeout_seconds(query: Any, default: float) -> float:
    if isinstance(query, Mapping):
        for key in ("timeout", "time_limit", "timeout_sec", "timeout_seconds"):
            if query.get(key):
                try:
                    return float(query[key])
                except (TypeError, ValueError):
                    pass
    return float(default or 300.0)


def _query_has_hard_logic(query: Any) -> bool:
    return isinstance(query, Mapping) and bool(query.get("hard_logic_py"))


def _without_oracle_fields(query: Any) -> Any:
    if not isinstance(query, Mapping):
        return query
    result = dict(query)
    for key in ("hard_logic", "hard_logic.py", "hard_logic_py", "hard_logic_nl"):
        result.pop(key, None)
    return result


def _query_uid(query: Any, prob_idx: Any) -> str:
    if isinstance(query, Mapping):
        for key in ("uid", "id", "query_id", "prob_idx"):
            if query.get(key):
                return str(query[key])
    return str(prob_idx or "unknown")


def _fallback_train(
    train_id: str,
    start: str,
    end: str,
    start_time: str,
    end_time: str,
    people: int,
) -> Dict[str, Any]:
    return {
        "type": "train",
        "TrainID": train_id,
        "start": start,
        "end": end,
        "start_time": start_time,
        "end_time": end_time,
        "tickets": people,
        "price": 0.0,
        "cost": 0.0,
        "transports": [],
    }


def _fallback_accommodation(
    position: str,
    people: int,
    start_time: str,
    end_time: str,
) -> Dict[str, Any]:
    room_type = 2 if people > 1 else 1
    rooms = max(1, math.ceil(people / room_type))
    return {
        "type": "accommodation",
        "position": position,
        "room_type": room_type,
        "rooms": rooms,
        "start_time": start_time,
        "end_time": end_time,
        "price": 0.0,
        "cost": 0.0,
        "transports": [],
    }


def _safe_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _clean(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _exception_payload(exc: Exception) -> Dict[str, Any]:
    return {
        "type": type(exc).__name__,
        "message": str(exc),
        "traceback": traceback.format_exc(),
    }


def _report_payload(report: Any) -> Any:
    if report is None:
        return None
    if isinstance(report, Mapping):
        return _json_safe(report)
    if hasattr(report, "to_dict"):
        try:
            return _json_safe(report.to_dict())
        except Exception:
            pass
    return _json_safe(report)


def _json_safe(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return _json_safe(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except Exception:
            pass
    return value
