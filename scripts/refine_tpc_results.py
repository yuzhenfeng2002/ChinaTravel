"""Refine saved TPC result JSON files with guarded local search.

This is a post-processing utility for experiments. It does not change the
official evaluator and only saves a refined plan when the local hard dimensions
are no worse than the warm-start plan.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from chinatravel.agent.tpc_agent.or_bridge import (  # noqa: E402
    CandidateGenerator,
    EnvAdapter,
    LocalSearchEngine,
    RouteMilpPlanner,
    parse_query,
    score_proxy,
)
from chinatravel.agent.tpc_agent.or_bridge.free_route_alns import FreeRouteALNSPlanner  # noqa: E402
from chinatravel.agent.tpc_agent.or_bridge.milp_planner import HAS_GUROBI  # noqa: E402
from chinatravel.agent.tpc_agent.or_bridge.plan_builder import build_plan_json  # noqa: E402
from chinatravel.agent.tpc_agent.or_loop.data.candidate_expander import CandidateExpander  # noqa: E402
from chinatravel.data.load_datasets import load_query, save_json_file  # noqa: E402


def main() -> None:
    args = _parse_args()
    _apply_env_defaults(args)

    # Do not set oracle_translation=False here: load_query_local only strips
    # hard_logic fields when that attribute is present and false. For a guarded
    # post-run refiner, fresh scoring should mirror eval_tpc.py.
    split_args = SimpleNamespace(splits=args.splits, lang=args.lang)
    query_ids, query_data = load_query(split_args)
    selected_ids = _selected_uids(args, query_ids)

    base_dir = _result_dir(args.base_dir)
    out_dir = _result_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runtime_log = out_dir / "{}_runtime.log".format(args.summary_name)
    summary_path = out_dir / "{}.json".format(args.summary_name)
    existing_rows_by_uid = _existing_summary_rows(summary_path) if args.resume else {}

    adapter = EnvAdapter(lang=args.lang)
    rows: List[Dict[str, Any]] = []
    started = time.time()

    for ordinal, uid in enumerate(selected_ids, start=1):
        out_file = out_dir / "{}.json".format(uid)
        if args.resume and out_file.exists():
            rows.append(existing_rows_by_uid.get(uid, {"uid": uid, "status": "skipped_existing"}))
            continue

        row_started = time.time()
        base_file = base_dir / "{}.json".format(uid)
        if not base_file.exists():
            rows.append({"uid": uid, "status": "missing_base"})
            continue

        try:
            query = query_data[uid]
            search_query = _without_hard_logic(query) if args.proxy_search else query
            base_plan = _read_json(base_file)
            before = score_proxy(query, base_plan)
            before_ddr = _score_at(before, 4)
            if args.skip_ddr_at_least >= 0 and before_ddr is not None and before_ddr >= args.skip_ddr_at_least:
                save_json_file(base_plan, str(out_file))
                row = {
                    "uid": uid,
                    "status": "copied_ddr_target_met",
                    "before": list(before),
                    "after": list(before),
                    "saved": list(before),
                    "before_ddr": _score_at(before, 4),
                    "after_ddr": _score_at(before, 4),
                    "saved_ddr": _score_at(before, 4),
                    "before_dav": _score_at(before, 5),
                    "after_dav": _score_at(before, 5),
                    "saved_dav": _score_at(before, 5),
                    "before_att_score": _score_at(before, 6),
                    "after_att_score": _score_at(before, 6),
                    "saved_att_score": _score_at(before, 6),
                    "before_avg_meals": _score_at(before, 7),
                    "after_avg_meals": _score_at(before, 7),
                    "saved_avg_meals": _score_at(before, 7),
                    "best_label": "copied",
                    "evaluated": 0,
                    "accepted": 0,
                    "rejected": 0,
                    "local_max_neighbors": 0,
                    "local_time_budget_sec": 0.0,
                    "elapsed": round(time.time() - row_started, 3),
                }
                rows.append(row)
                with runtime_log.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(_compact_row(row), ensure_ascii=False) + "\n")
                if ordinal % max(1, args.progress_every) == 0:
                    _print_progress(ordinal, selected_ids, rows, started)
                _write_summary(summary_path, args, rows, selected_ids, started)
                continue

            task = parse_query(search_query, use_llm=False)
            if not getattr(task, "uid", None):
                task.uid = uid

            pool = CandidateGenerator(adapter).generate(task)
            before_counts = _pool_counts(pool)
            pool = _expand_pool(pool, task, adapter, args.expand_domains, args.expand_top_k)
            after_counts = _pool_counts(pool)
            route_milp_starts, route_milp_log = _route_milp_starts(
                args,
                query=query,
                search_query=search_query,
                task=task,
                pool=pool,
                adapter=adapter,
                base_plan=base_plan,
                before=before,
            )
            free_route_starts, free_route_log = _free_route_alns_starts(
                args,
                query=query,
                search_query=search_query,
                task=task,
                pool=pool,
                adapter=adapter,
                base_plan=base_plan,
                before=before,
            )

            local_max_neighbors, local_time_budget = _adaptive_search_budget(args, before)
            result = LocalSearchEngine(env_adapter=adapter, lang=args.lang, seed=args.seed).search(
                query=search_query,
                initial_plans=[("warm", base_plan)] + free_route_starts + route_milp_starts,
                task_ir=task,
                candidate_pool=pool,
                max_neighbors=local_max_neighbors,
                time_budget_sec=local_time_budget,
            )
            after = score_proxy(query, result.plan)
            if after and _hard_prefix(after) >= _hard_prefix(before) and after > tuple(before):
                saved_plan = result.plan
                saved = after
                status = "kept_refined"
            elif after and _hard_prefix(after) < _hard_prefix(before):
                saved_plan = base_plan
                saved = tuple(before)
                status = "fallback_hard_drop"
            else:
                saved_plan = base_plan
                saved = tuple(before)
                status = "kept_base_no_improvement"

            save_json_file(saved_plan, str(out_file))
            row = {
                "uid": uid,
                "status": status,
                "before": list(before),
                "after": list(after),
                "saved": list(saved),
                "before_ddr": _score_at(before, 4),
                "after_ddr": _score_at(after, 4),
                "saved_ddr": _score_at(saved, 4),
                "before_dav": _score_at(before, 5),
                "after_dav": _score_at(after, 5),
                "saved_dav": _score_at(saved, 5),
                "before_att_score": _score_at(before, 6),
                "after_att_score": _score_at(after, 6),
                "saved_att_score": _score_at(saved, 6),
                "before_avg_meals": _score_at(before, 7),
                "after_avg_meals": _score_at(after, 7),
                "saved_avg_meals": _score_at(saved, 7),
                "best_label": result.best_label,
                "evaluated": result.evaluated_neighbors,
                "accepted": result.accepted_neighbors,
                "rejected": result.rejected_neighbors,
                "local_max_neighbors": local_max_neighbors,
                "local_time_budget_sec": local_time_budget,
                "pool_counts_before": before_counts,
                "pool_counts_after": after_counts,
                "free_route_alns": free_route_log,
                "route_milp": route_milp_log,
                "guard": result.constraint_guard,
                "proxy_score": list(result.score or ()),
                "improvements": result.improvements,
                "elapsed": round(time.time() - row_started, 3),
            }
        except Exception as exc:
            if base_file.exists():
                save_json_file(_read_json(base_file), str(out_file))
            row = {
                "uid": uid,
                "status": "fallback_error",
                "error": "{}: {}".format(type(exc).__name__, exc),
                "elapsed": round(time.time() - row_started, 3),
            }

        rows.append(row)
        with runtime_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(_compact_row(row), ensure_ascii=False) + "\n")
        if ordinal % max(1, args.progress_every) == 0:
            _print_progress(ordinal, selected_ids, rows, started)
        _write_summary(summary_path, args, rows, selected_ids, started)

    _write_summary(summary_path, args, rows, selected_ids, started)
    final_payload = _summary_payload(args, rows, selected_ids, started)
    if not args.print_full_summary:
        final_payload = dict(final_payload)
        final_payload["rows"] = "{} rows written to {}".format(len(rows), summary_path)
    print(json.dumps(final_payload, indent=2), flush=True)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", default="TPC_IJCAI_2026_phase1")
    parser.add_argument("--lang", default="en", choices=["en", "zh"])
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--uids", default="")
    parser.add_argument("--uid-file", default="")
    parser.add_argument("--low-ddr-summary", default="")
    parser.add_argument("--low-ddr-limit", type=int, default=0)
    parser.add_argument("--low-ddr-threshold", type=float, default=1.01)
    parser.add_argument("--expand-domains", default="restaurant,attraction")
    parser.add_argument("--expand-top-k", type=int, default=0)
    parser.add_argument("--full-candidates", action="store_true")
    parser.add_argument("--full-candidate-limit", type=int, default=100000)
    parser.add_argument("--max-neighbors", type=int, default=160)
    parser.add_argument("--time-budget-sec", type=float, default=60.0)
    parser.add_argument("--adaptive-by-ddr", action="store_true")
    parser.add_argument("--medium-ddr-threshold", type=float, default=0.67)
    parser.add_argument("--high-ddr-threshold", type=float, default=0.9)
    parser.add_argument("--medium-max-neighbors", type=int, default=180)
    parser.add_argument("--medium-time-budget-sec", type=float, default=45.0)
    parser.add_argument("--high-max-neighbors", type=int, default=72)
    parser.add_argument("--high-time-budget-sec", type=float, default=18.0)
    parser.add_argument("--skip-ddr-at-least", type=float, default=-1.0)
    parser.add_argument("--seed", type=int, default=223)
    parser.add_argument("--summary-name", default="_refine_summary")
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--print-full-summary", action="store_true")
    parser.add_argument("--proxy-search", action="store_true")
    parser.add_argument("--route-milp", action="store_true")
    parser.add_argument("--route-milp-time-limit", type=int, default=20)
    parser.add_argument("--route-milp-candidates-per-slot", type=int, default=8)
    parser.add_argument("--route-milp-max-solutions", type=int, default=3)
    parser.add_argument("--free-route-alns", action="store_true")
    parser.add_argument("--free-route-alns-time-limit", type=float, default=30.0)
    parser.add_argument("--free-route-alns-iterations", type=int, default=80)
    parser.add_argument("--free-route-alns-max-starts", type=int, default=3)
    return parser.parse_args()


def _apply_env_defaults(args: argparse.Namespace) -> None:
    os.environ.setdefault("TPC_V2_LOCAL_SEARCH_ALNS", "1")
    os.environ.setdefault("TPC_V2_ALNS_USE_PACKAGE", "1")
    if args.full_candidates:
        os.environ["TPC_V2_ALNS_FULL_CANDIDATES"] = "1"
        os.environ["TPC_V2_ALNS_FULL_CANDIDATE_LIMIT"] = str(max(1, args.full_candidate_limit))


def _selected_uids(args: argparse.Namespace, query_ids: Sequence[str]) -> List[str]:
    selected: List[str] = []
    if args.uids:
        selected.extend(uid.strip() for uid in args.uids.replace(",", " ").split() if uid.strip())
    if args.uid_file:
        selected.extend(
            line.strip()
            for line in Path(args.uid_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    if args.low_ddr_summary:
        summary = _read_json(Path(args.low_ddr_summary))
        rows = [
            row
            for row in summary.get("rows", [])
            if isinstance(row, Mapping) and float(row.get("saved_ddr", 0.0) or 0.0) < args.low_ddr_threshold
        ]
        rows.sort(key=lambda row: (float(row.get("saved_ddr", 0.0) or 0.0), -float(row.get("saved_dav", 0.0) or 0.0)))
        if args.low_ddr_limit > 0:
            rows = rows[: args.low_ddr_limit]
        selected.extend(str(row.get("uid")) for row in rows if row.get("uid"))
    if not selected:
        selected = list(query_ids)
    valid = set(query_ids)
    deduped: List[str] = []
    seen = set()
    for uid in selected:
        if uid in valid and uid not in seen:
            deduped.append(uid)
            seen.add(uid)
    return deduped


def _existing_summary_rows(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    try:
        payload = _read_json(path)
    except Exception:
        return {}
    rows = payload.get("rows", []) if isinstance(payload, Mapping) else []
    result: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        if isinstance(row, dict) and row.get("uid"):
            result[str(row["uid"])] = row
    return result


def _expand_pool(pool: Any, task: Any, adapter: Any, domains: str, top_k_arg: int) -> Any:
    expander = CandidateExpander(adapter)
    top_k: Optional[int] = None if top_k_arg <= 0 else top_k_arg
    current = pool
    for token in [item.strip() for item in domains.split(",") if item.strip()]:
        domain, _, mode = token.partition(":")
        filters: Dict[str, Any] = {}
        if mode:
            filters["mode"] = mode
        current = expander.expand(current, task, domain=domain, filters=filters, top_k=top_k, reason="saved_result_refinement")
    return current


def _route_milp_starts(
    args: argparse.Namespace,
    query: Mapping[str, Any],
    search_query: Mapping[str, Any],
    task: Any,
    pool: Any,
    adapter: Any,
    base_plan: Mapping[str, Any],
    before: Sequence[Any],
) -> Tuple[List[Tuple[str, Dict[str, Any]]], Dict[str, Any]]:
    if not args.route_milp:
        return [], {"enabled": False}
    log: Dict[str, Any] = {
        "enabled": True,
        "has_gurobi": bool(HAS_GUROBI),
        "time_limit": int(args.route_milp_time_limit),
        "candidates_per_slot": int(args.route_milp_candidates_per_slot),
        "max_solutions": int(args.route_milp_max_solutions),
    }
    if not HAS_GUROBI:
        log["status"] = "skipped_no_gurobi"
        return [], log
    started = time.time()
    try:
        planner = RouteMilpPlanner(
            time_limit=max(1, int(args.route_milp_time_limit)),
            candidates_per_slot=max(1, int(args.route_milp_candidates_per_slot)),
        )
        templates = [_route_milp_high_density_template(task)]
        drafts = planner.solve_many(
            task,
            pool,
            template_set=templates,
            request={"time_limit": max(1, int(args.route_milp_time_limit))},
            env_adapter=adapter,
            max_solutions=max(1, int(args.route_milp_max_solutions)),
            seed_plan=base_plan,
        )
        starts: List[Tuple[str, Dict[str, Any]]] = []
        scored: List[Dict[str, Any]] = []
        for index, draft in enumerate(drafts or [], start=1):
            plan = build_plan_json(task, draft, env_adapter=adapter)
            score = tuple(score_proxy(query, plan))
            accepted = bool(score and _hard_prefix(score) >= _hard_prefix(before))
            scored.append(
                {
                    "index": index,
                    "accepted": accepted,
                    "score": list(score),
                    "metadata": getattr(draft, "metadata", {}) or {},
                }
            )
            if accepted:
                starts.append(("route_milp_{}".format(index), plan))
        log.update(
            {
                "status": "ok",
                "draft_count": len(drafts or []),
                "accepted_start_count": len(starts),
                "diagnostics": planner.diagnostics(),
                "candidates": scored,
                "elapsed": round(time.time() - started, 3),
            }
        )
        return starts, log
    except Exception as exc:
        log.update(
            {
                "status": "error",
                "error": "{}: {}".format(type(exc).__name__, exc),
                "elapsed": round(time.time() - started, 3),
            }
        )
        return [], log


def _route_milp_high_density_template(task: Any) -> Dict[str, Any]:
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
                _slot(day, "restaurant", "dinner", "19:00", "20:00"),
            ]
        )
    return {"name": "route_milp_eval_pref_dense", "slots": slots}


def _free_route_alns_starts(
    args: argparse.Namespace,
    query: Mapping[str, Any],
    search_query: Mapping[str, Any],
    task: Any,
    pool: Any,
    adapter: Any,
    base_plan: Mapping[str, Any],
    before: Sequence[Any],
) -> Tuple[List[Tuple[str, Dict[str, Any]]], Dict[str, Any]]:
    if not args.free_route_alns:
        return [], {"enabled": False}
    log: Dict[str, Any] = {
        "enabled": True,
        "time_limit": float(args.free_route_alns_time_limit),
        "iterations": int(args.free_route_alns_iterations),
        "max_starts": int(args.free_route_alns_max_starts),
    }
    started = time.time()
    try:
        planner = FreeRouteALNSPlanner(
            iterations=max(1, int(args.free_route_alns_iterations)),
            time_limit=max(1.0, float(args.free_route_alns_time_limit)),
            max_starts=max(1, int(args.free_route_alns_max_starts)),
            seed=int(args.seed),
        )
        candidates, planner_log = planner.solve_many(
            task=task,
            pool=pool,
            base_plan=base_plan,
            query=search_query,
            env_adapter=adapter,
            max_solutions=max(1, int(args.free_route_alns_max_starts)),
        )
        starts: List[Tuple[str, Dict[str, Any]]] = []
        scored: List[Dict[str, Any]] = []
        for index, candidate in enumerate(candidates or [], start=1):
            official_score = tuple(score_proxy(query, candidate.plan))
            accepted = bool(official_score and _hard_prefix(official_score) >= _hard_prefix(before))
            scored.append(
                {
                    "index": index,
                    "accepted": accepted,
                    "search_score": list(candidate.score or ()),
                    "score": list(official_score),
                    "metadata": candidate.metadata,
                }
            )
            if accepted:
                starts.append(("free_route_alns_{}".format(index), candidate.plan))
        log.update(
            {
                "status": "ok",
                "candidate_count": len(candidates or []),
                "accepted_start_count": len(starts),
                "planner": planner_log,
                "candidates": scored,
                "elapsed": round(time.time() - started, 3),
            }
        )
        return starts, log
    except Exception as exc:
        log.update(
            {
                "status": "error",
                "error": "{}: {}".format(type(exc).__name__, exc),
                "elapsed": round(time.time() - started, 3),
            }
        )
        return [], log


def _slot(day: int, kind: str, meal: str, start: str, end: str) -> Dict[str, Any]:
    return {
        "id": "{}_{}_{}_{}".format(kind, meal or "visit", day, start.replace(":", "")),
        "day": day,
        "kind": kind,
        "meal": meal,
        "start": start,
        "end": end,
    }


def _result_dir(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _pool_counts(pool: Any) -> Dict[str, int]:
    if hasattr(pool, "counts"):
        return dict(pool.counts())
    return {
        "hotel": len(getattr(pool, "hotel_options", []) or []),
        "attraction": len(getattr(pool, "attraction_options", []) or []),
        "restaurant": len(getattr(pool, "restaurant_options", []) or []),
        "intercity": len(getattr(pool, "intercity_options", []) or []),
        "innercity": len(getattr(pool, "innercity_options", []) or []),
    }


def _hard_prefix(score: Sequence[Any]) -> Tuple[Any, Any, Any]:
    score = tuple(score or ())
    return tuple(score[:3]) if len(score) >= 3 else (0, 0, 0)


def _score_at(score: Sequence[Any], index: int) -> Optional[float]:
    try:
        return float(tuple(score)[index])
    except Exception:
        return None


def _adaptive_search_budget(args: argparse.Namespace, score: Sequence[Any]) -> Tuple[int, float]:
    if not args.adaptive_by_ddr:
        return args.max_neighbors, args.time_budget_sec
    ddr = _score_at(score, 4)
    if ddr is None or ddr < args.medium_ddr_threshold:
        return args.max_neighbors, args.time_budget_sec
    if ddr < args.high_ddr_threshold:
        return args.medium_max_neighbors, args.medium_time_budget_sec
    return args.high_max_neighbors, args.high_time_budget_sec


def _improved(row: Mapping[str, Any], after_key: str, before_key: str) -> bool:
    try:
        return float(row.get(after_key, 0.0) or 0.0) > float(row.get(before_key, 0.0) or 0.0)
    except Exception:
        return False


def _compact_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    keys = (
        "uid",
        "status",
        "before_ddr",
        "saved_ddr",
        "before_avg_meals",
        "saved_avg_meals",
        "before_dav",
        "saved_dav",
        "before_att_score",
        "saved_att_score",
        "best_label",
        "evaluated",
        "accepted",
        "elapsed",
        "error",
    )
    return {key: row.get(key) for key in keys}


def _print_progress(ordinal: int, selected_ids: Sequence[str], rows: Sequence[Mapping[str, Any]], started: float) -> None:
    print(
        "processed {}/{} refined={} ddr_up={} copied={} hard_drop={} errors={} elapsed={:.1f}s".format(
            ordinal,
            len(selected_ids),
            sum(1 for item in rows if item.get("status") == "kept_refined"),
            sum(1 for item in rows if _improved(item, "saved_ddr", "before_ddr")),
            sum(1 for item in rows if item.get("status") == "copied_ddr_target_met"),
            sum(1 for item in rows if item.get("status") == "fallback_hard_drop"),
            sum(1 for item in rows if item.get("status") == "fallback_error"),
            time.time() - started,
        ),
        flush=True,
    )


def _without_hard_logic(query: Mapping[str, Any]) -> Dict[str, Any]:
    stripped = dict(query or {})
    for key in ("hard_logic", "hard_logic_py", "hard_logic_nl"):
        stripped.pop(key, None)
    return stripped


def _write_summary(path: Path, args: argparse.Namespace, rows: List[Dict[str, Any]], selected_ids: Sequence[str], started: float) -> None:
    path.write_text(json.dumps(_summary_payload(args, rows, selected_ids, started), ensure_ascii=False, indent=2), encoding="utf-8")


def _summary_payload(args: argparse.Namespace, rows: List[Dict[str, Any]], selected_ids: Sequence[str], started: float) -> Dict[str, Any]:
    return {
        "split": args.splits,
        "base_dir": args.base_dir,
        "out_dir": args.out_dir,
        "processed": len(rows),
        "total": len(selected_ids),
        "refined_saved": sum(1 for row in rows if row.get("status") == "kept_refined"),
        "ddr_up": sum(1 for row in rows if _improved(row, "saved_ddr", "before_ddr")),
        "dav_up": sum(1 for row in rows if _improved(row, "saved_dav", "before_dav")),
        "att_up": sum(1 for row in rows if _improved(row, "saved_att_score", "before_att_score")),
        "copied_ddr_target_met": sum(1 for row in rows if row.get("status") == "copied_ddr_target_met"),
        "fallback_hard_drop": sum(1 for row in rows if row.get("status") == "fallback_hard_drop"),
        "errors": sum(1 for row in rows if row.get("status") == "fallback_error"),
        "elapsed_sec": round(time.time() - started, 2),
        "settings": {
            "expand_domains": args.expand_domains,
            "expand_top_k": args.expand_top_k,
            "full_candidates": bool(args.full_candidates),
            "full_candidate_limit": args.full_candidate_limit,
            "max_neighbors": args.max_neighbors,
            "time_budget_sec": args.time_budget_sec,
            "adaptive_by_ddr": bool(args.adaptive_by_ddr),
            "medium_ddr_threshold": args.medium_ddr_threshold,
            "high_ddr_threshold": args.high_ddr_threshold,
            "medium_max_neighbors": args.medium_max_neighbors,
            "medium_time_budget_sec": args.medium_time_budget_sec,
            "high_max_neighbors": args.high_max_neighbors,
            "high_time_budget_sec": args.high_time_budget_sec,
            "skip_ddr_at_least": args.skip_ddr_at_least,
            "seed": args.seed,
            "route_milp": bool(args.route_milp),
            "route_milp_time_limit": args.route_milp_time_limit,
            "route_milp_candidates_per_slot": args.route_milp_candidates_per_slot,
            "route_milp_max_solutions": args.route_milp_max_solutions,
            "free_route_alns": bool(args.free_route_alns),
            "free_route_alns_time_limit": args.free_route_alns_time_limit,
            "free_route_alns_iterations": args.free_route_alns_iterations,
            "free_route_alns_max_starts": args.free_route_alns_max_starts,
        },
        "rows": rows,
    }


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
