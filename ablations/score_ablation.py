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
import sys
from pathlib import Path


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
    dav, att, ddr = (float(x) * 100 for x in pref)
    overall = (
        0.1 * mic_epr + 0.1 * mac_epr + 0.25 * c_lpr
        + 0.05 * dav + 0.05 * att + 0.05 * ddr + 0.4 * fpr
    )
    aggregate = {
        "MicEPR": mic_epr, "MacEPR": mac_epr, "C-LPR": c_lpr, "FPR": fpr,
        "DAV": dav, "ATT": att, "DDR": ddr, "Overall": overall,
        "n_pass": len(all_pass),
    }

    # Per-query detail: the evaluator's tables hold one row per query.
    env_rows = {str(r["data_id"]): r for r in env_table.to_dict(orient="records")}
    logic_rows = {str(r["data_id"]): r for r in logic_table.to_dict(orient="records")}
    per_query = {}
    for uid in uids:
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
    return aggregate, per_query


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
    for method in args.methods:
        plans = load_plans(Path(args.results_root) / method, uids)
        row, per_query = score_method(uids, queries, plans, args.lang)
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
    text = "\n".join(lines)
    print(text)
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


if __name__ == "__main__":
    main()
