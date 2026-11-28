"""Score LLM4OR4TPC ablation runs with the official TPC evaluator.

Run from the root of a ChinaTravel checkout (it imports the repo's evaluator).
Metrics mirror eval_tpc.py: Mic.EPR, Mac.EPR, C-LPR, FPR, DAV, ATT, DDR and the
TPC overall score, plus runtime and fallback counts from the harness summary.
With --out, also writes <out>_per_query.csv: one row per configuration and
query (pass/fail per stage, failed commonsense checks, constraints passed,
DAV/ATT/DDR, harness status, runtime, LLM calls).

Example:
  python score_ablation.py --queries ablations/queries \
      --results-root ablations/results --logs-root agent_env/phase2_logs \
      --methods full no_llm --out ablations/summary
"""

import argparse
import contextlib
import io
import json
import os
import re
import sys
from pathlib import Path


def constraint_type(dsl):
    """Coarse type of one hard_logic_py constraint, from the DSL functions it uses."""
    text = str(dsl or "")
    calls = set(re.findall(r"\b([a-z_]+)\(", text))
    any_of = " (any-of)" if "result_list" in text else ""
    if calls <= {"day_count"} and "day_count" in calls:
        return "basic: days"
    if calls <= {"people_count"} and "people_count" in calls:
        return "basic: people"
    if "metro_tickets" in calls or "activity_tickets" in calls:
        return "basic: tickets per person"
    if "taxi_cars" in calls:
        return "basic: taxi cars"
    if "poi_distance" in calls:
        return "hotel near POI" + any_of
    if calls & {"activity_start_time", "activity_end_time", "activity_time"} and "activity_cost" not in calls:
        return "visit time window" + any_of
    if "innercity_transport_distance" in calls:
        return "local mode by distance" + any_of
    if calls & {"intercity_transport_origin", "intercity_transport_type", "intercity_transport_destination"} and "activity_cost" not in calls:
        return "intercity mode" + any_of
    if "room_type" in calls and "activity_cost" not in calls:
        return "room type" + any_of
    if "room_count" in calls and "activity_cost" not in calls:
        return "room count" + any_of
    if "accommodation_type" in calls and "activity_cost" not in calls:
        return "hotel feature" + any_of
    if "attraction_type" in calls and "activity_cost" not in calls:
        return "attraction type" + any_of
    if "restaurant_type" in calls and "activity_cost" not in calls:
        return "cuisine" + any_of
    if "activity_cost" in calls or "innercity_transport_cost" in calls:
        if "innercity_transport_cost" in calls and "activity_cost" not in calls:
            return "budget: local transport" + any_of
        if "attraction" in text and "accommodation" not in text and "breakfast" not in text:
            return "budget: attractions" + any_of
        if "breakfast" in text and "attraction" not in text:
            return "budget: restaurants" + any_of
        if "accommodation" in text and "attraction" not in text and "breakfast" not in text:
            return "budget: hotel" + any_of
        if "airplane" in text or "train" in text:
            return "budget: intercity" + any_of
        return "budget: total/other" + any_of
    if "innercity_transport_type" in calls or "'transportation'" in text:
        return "local transport mode" + any_of
    if "activity_position" in calls:
        if "accommodation" in text:
            return "hotel name" + any_of
        if "breakfast" in text or "lunch" in text or "dinner" in text:
            return "restaurant name" + any_of
        if "attraction" in text:
            return "attraction name" + any_of
    return "other" + any_of


def load_queries(query_dir):
    queries = {}
    for path in sorted(Path(query_dir).glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if "hard_logic_py" not in record:
            raise SystemExit("{} has no hard_logic_py; scoring needs ground truth".format(path))
        queries[str(record["uid"])] = record
    return queries


def load_plans(result_dir, uids):
    plans = {}
    for uid in uids:
        path = Path(result_dir) / "{}.json".format(uid)
        try:
            plans[uid] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        except Exception:
            plans[uid] = {}
    return plans


def score_method(uids, queries, plans, lang):
    from chinatravel.evaluation.commonsense_constraint import evaluate_commonsense_constraints
    from chinatravel.evaluation.hard_constraint import evaluate_hard_constraints_v2
    from chinatravel.evaluation.schema_constraint import evaluate_schema_constraints
    from chinatravel.evaluation.utils import load_json_file
    from eval_tpc import cal_default_pr_score

    schema = load_json_file("chinatravel/evaluation/output_schema.json")
    with contextlib.redirect_stdout(io.StringIO()):
        _, _, schema_pass = evaluate_schema_constraints(uids, plans, schema=schema)
        mac_epr, mic_epr, env_table, env_pass = evaluate_commonsense_constraints(
            uids, queries, plans, verbose=False, lang=lang
        )
        _, _, _, c_lpr, logic_table, logic_pass = evaluate_hard_constraints_v2(
            uids, queries, plans, env_pass_id=env_pass, verbose=False, lang=lang
        )
        all_pass = list(set(schema_pass) & set(env_pass) & set(logic_pass))
        fpr = 100.0 * len(all_pass) / len(uids)
        pref = cal_default_pr_score(uids, queries, plans, all_pass)
        per_query_pref = {
            uid: cal_default_pr_score([uid], queries, plans, all_pass) for uid in uids
        }
        # Diagnostic (not official): preference metrics over every plan that
        # passes the environment checks, so quality is visible when FPR is low.
        env_pref = cal_default_pr_score(uids, queries, plans, list(env_pass))
    dav, att, ddr = (float(x) * 100 for x in pref)
    overall = (
        0.1 * mic_epr + 0.1 * mac_epr + 0.25 * c_lpr
        + 0.05 * dav + 0.05 * att + 0.05 * ddr + 0.4 * fpr
    )
    aggregate = {
        "MicEPR": mic_epr, "MacEPR": mac_epr, "C-LPR": c_lpr, "FPR": fpr,
        "DAV": dav, "ATT": att, "DDR": ddr, "Overall": overall,
        "n_pass": len(all_pass),
        "DAV_env": float(env_pref[0]) * 100, "ATT_env": float(env_pref[1]) * 100,
        "DDR_env": float(env_pref[2]) * 100,
    }

    # Per-query detail: the evaluator's tables hold one row per query.
    env_rows = {str(r["data_id"]): r for r in env_table.to_dict(orient="records")}
    logic_rows = {str(r["data_id"]): r for r in logic_table.to_dict(orient="records")}
    per_query = {}
    per_constraint = []
    for uid in uids:
        dsl_list = queries[uid].get("hard_logic_py") or []
        logic_row_c = logic_rows.get(uid, {})
        for idx, dsl in enumerate(dsl_list):
            value = logic_row_c.get("logic_py_{}".format(idx))
            ok = None if value is None or value != value else int(value) == 1
            per_constraint.append({
                "uid": uid, "idx": idx, "type": constraint_type(dsl),
                "passed": ok, "dsl": " ; ".join(line.strip() for line in str(dsl).splitlines() if line.strip()),
            })
        env_row = env_rows.get(uid, {})
        failed_checks = [k for k, v in env_row.items() if k != "data_id" and v and v == v]
        logic_row = logic_rows.get(uid, {})
        n_constraints = len(queries[uid].get("hard_logic_py") or [])
        passed = sum(
            1 for k, v in logic_row.items()
            if k.startswith("logic_py_") and v == v and v is not None and int(v) == 1
        )
        q_dav, q_att, q_ddr = (float(x) * 100 for x in per_query_pref[uid])
        per_query[uid] = {
            "schema_pass": uid in schema_pass,
            "env_pass": uid in env_pass,
            "env_checks_failed": len(failed_checks),
            "env_failures": "; ".join(failed_checks),
            "constraints": n_constraints,
            "constraints_passed": passed,
            "logic_pass": uid in logic_pass,
            "final_pass": uid in all_pass,
            "DAV": q_dav, "ATT": q_att, "DDR": q_ddr,
        }
    passed_share = [
        r["constraints_passed"] / r["constraints"] for r in per_query.values() if r["constraints"]
    ]
    aggregate["CSR"] = 100.0 * sum(passed_share) / len(passed_share) if passed_share else 0.0
    aggregate["le1_fail"] = sum(
        1 for r in per_query.values() if r["env_pass"] and r["constraints"] - r["constraints_passed"] <= 1
    )
    return aggregate, per_query, per_constraint


def harness_rows(logs_root, method):
    path = Path(logs_root) / method / "run_summary.json"
    if not path.exists():
        return {}, None
    summary = json.loads(path.read_text(encoding="utf-8"))
    rows = {str(r.get("uid")): r for r in summary.get("rows", [])}
    return rows, summary.get("fallback_count")


def runtime_stats(logs_root, method):
    rows, fallbacks = harness_rows(logs_root, method)
    times = [float(r["elapsed_seconds"]) for r in rows.values() if "elapsed_seconds" in r]
    if not rows:
        return {}
    return {
        "mean_s": sum(times) / len(times) if times else None,
        "max_s": max(times) if times else None,
        "fallbacks": fallbacks,
        "statuses": sorted({r.get("status") for r in rows.values()}),
    }


def llm_usage(logs_root, method):
    """Count LLM calls that succeeded or failed, from the planner's per-query logs.

    A failed call (bad key, timeout, unreachable endpoint) silently falls back
    to the deterministic path, so check this before trusting an LLM ablation.
    """
    def api_failure(text):
        text = str(text or "")
        return "request failed" in text or "Error" in text or "timed out" in text

    ok = err = 0
    per_query = {}
    if not Path(logs_root, method, "or_loop").is_dir():
        return {"llm_ok": None, "llm_err": None}, {}  # baseline agents: not logged
    for path in Path(logs_root, method, "or_loop").glob("*.json"):
        try:
            log = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        before = (ok, err)
        # Conditional NL parser: "called" means the model answered (its content
        # may still be rejected by the sanitizer); an exception means it failed.
        parser = ((log.get("parsed_task") or {}).get("metadata") or {}).get("llm_parser") or {}
        if api_failure(parser.get("error")):
            err += 1
        elif parser.get("called"):
            ok += 1
        audit = log.get("llm_parser_audit") or {}
        if audit.get("called"):
            if api_failure(audit.get("error")):
                err += 1
            else:
                ok += 1
        for report in (log.get("metadata") or {}).get("llm_supervision_reports") or []:
            warnings = " ".join(str(w) for w in report.get("warnings") or [])
            if report.get("status") == "ok":
                ok += 1
            elif api_failure(warnings):
                err += 1
        per_query[path.stem] = {"llm_ok": ok - before[0], "llm_err": err - before[1]}
    return {"llm_ok": ok, "llm_err": err}, per_query


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--queries", required=True)
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--logs-root", default="agent_env/phase2_logs")
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--lang", default="en", choices=["en", "zh"])
    parser.add_argument("--out", default=None, help="Output path prefix for .md and .json")
    args = parser.parse_args()

    sys.path.insert(0, os.getcwd())
    queries = load_queries(args.queries)
    uids = sorted(queries)
    table = {}
    detail = []
    constraint_rows = []
    for method in args.methods:
        plans = load_plans(Path(args.results_root) / method, uids)
        row, per_query, per_constraint = score_method(uids, queries, plans, args.lang)
        for item in per_constraint:
            item["config"] = method
        constraint_rows.extend(per_constraint)
        row.update(runtime_stats(args.logs_root, method))
        llm_total, llm_per_query = llm_usage(args.logs_root, method)
        row.update(llm_total)
        row["n"] = len(uids)
        table[method] = row
        harness, _ = harness_rows(args.logs_root, method)
        for uid in uids:
            record = {"config": method, "uid": uid}
            record.update(per_query[uid])
            record["status"] = harness.get(uid, {}).get("status")
            record["elapsed_s"] = harness.get(uid, {}).get("elapsed_seconds")
            record.update(llm_per_query.get(uid, {"llm_ok": None, "llm_err": None}) if llm_total["llm_ok"] is not None else {"llm_ok": "", "llm_err": ""})
            record["start_city"] = queries[uid].get("start_city")
            record["target_city"] = queries[uid].get("target_city")
            record["days"] = queries[uid].get("days")
            detail.append(record)

    cols = ["MicEPR", "MacEPR", "C-LPR", "FPR", "DAV", "ATT", "DDR", "Overall"]
    lines = [
        "| Config | " + " | ".join(cols) + " | Pass | Mean s | Max s | Fallbacks | LLM ok/err |",
        "|---" * (len(cols) + 6) + "|",
    ]
    for method, row in table.items():
        cells = ["{:.1f}".format(row[c]) for c in cols]
        mean_s = "{:.1f}".format(row["mean_s"]) if row.get("mean_s") is not None else "-"
        max_s = "{:.1f}".format(row["max_s"]) if row.get("max_s") is not None else "-"
        lines.append(
            "| {} | {} | {}/{} | {} | {} | {} | {} |".format(
                method, " | ".join(cells), row["n_pass"], row["n"], mean_s, max_s,
                row.get("fallbacks", "-"),
                "n/a" if row["llm_ok"] is None else "{}/{}".format(row["llm_ok"], row["llm_err"]),
            )
        )
    lines += [
        "",
        "Finer view: CSR = mean share of each query's constraints satisfied; <=1 fail = queries",
        "that pass the environment checks and miss at most one constraint; DAV*/ATT*/DDR* =",
        "preference metrics over all environment-valid plans (diagnostic, not official).",
        "",
        "| Config | CSR | <=1 fail | DAV* | ATT* | DDR* |",
        "|---|---|---|---|---|---|",
    ]
    for method, row in table.items():
        lines.append("| {} | {:.1f} | {}/{} | {:.1f} | {:.1f} | {:.1f} |".format(
            method, row["CSR"], row["le1_fail"], row["n"], row["DAV_env"], row["ATT_env"], row["DDR_env"]))

    # Pass rate by constraint type, and which type is the only failure in near misses.
    types = sorted({r["type"] for r in constraint_rows})
    by_type = ["| Constraint type | n | " + " | ".join(table) + " |", "|---" * (len(table) + 2) + "|"]
    for ctype in types:
        cells, count = [], 0
        for method in table:
            rows_m = [r for r in constraint_rows if r["config"] == method and r["type"] == ctype]
            count = max(count, len(rows_m))
            judged = [r for r in rows_m if r["passed"] is not None]
            cells.append("{:.0f}%".format(100.0 * sum(r["passed"] for r in judged) / len(judged)) if judged else "-")
        by_type.append("| {} | {} | {} |".format(ctype, count, " | ".join(cells)))
    blockers = ["", "Queries failing exactly one constraint, by the type of that constraint:", "",
                "| Constraint type | " + " | ".join(table) + " |", "|---" * (len(table) + 1) + "|"]
    single = {}
    for method in table:
        failed = {}
        for r in constraint_rows:
            if r["config"] == method and r["passed"] is False:
                failed.setdefault(r["uid"], []).append(r["type"])
        for uid, ftypes in failed.items():
            if len(ftypes) == 1:
                single.setdefault(ftypes[0], {}).setdefault(method, 0)
                single[ftypes[0]][method] += 1
    for ctype in sorted(single, key=lambda t: -sum(single[t].values())):
        blockers.append("| {} | {} |".format(ctype, " | ".join(str(single[ctype].get(m, 0)) for m in table)))
    by_type_text = "\n".join(["Pass rate by constraint type (all queries):", ""] + by_type + blockers)
    text = "\n".join(lines)
    print(text)
    print()
    print(by_type_text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out + ".md").write_text(text + "\n", encoding="utf-8")
        Path(args.out + ".json").write_text(json.dumps(table, indent=2, default=str) + "\n", encoding="utf-8")
        import csv

        with open(args.out + "_per_query.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(detail[0].keys()))
            writer.writeheader()
            writer.writerows(detail)
        print("Per-query results: {}_per_query.csv".format(args.out))
        with open(args.out + "_per_constraint.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["config", "uid", "idx", "type", "passed", "dsl"])
            writer.writeheader()
            writer.writerows(constraint_rows)
        Path(args.out + "_by_type.md").write_text(by_type_text + "\n", encoding="utf-8")
        print("Per-constraint results: {}_per_constraint.csv; by type: {}_by_type.md".format(args.out, args.out))


if __name__ == "__main__":
    main()
