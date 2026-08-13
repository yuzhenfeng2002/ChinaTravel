"""Write UIDs whose saved plans miss raw DAV/ATT/DDR thresholds.

This helper intentionally does not call the official evaluator. It only reads a
result directory, computes raw preference quantities using the same symbolic
helpers used by evaluation, and writes a UID list for downstream refinement.
"""

from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Sequence, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from chinatravel.data.load_datasets import load_query  # noqa: E402
from chinatravel.symbol_verification.concept_func import func_dict  # noqa: E402


def main() -> None:
    args = _parse_args()
    result_dir = _path(args.result_dir)
    out_file = _path(args.out_file)
    summary_file = _path(args.summary_file) if args.summary_file else None

    query_ids, _query_data = load_query(SimpleNamespace(splits=args.splits, lang=args.lang))
    unmet: List[Dict[str, Any]] = []
    missing_files: List[str] = []
    reason_counts = {"dav": 0, "att": 0, "ddr": 0}

    for uid in query_ids:
        plan_file = result_dir / f"{uid}.json"
        if not plan_file.exists():
            missing_files.append(uid)
            continue
        plan = json.loads(plan_file.read_text(encoding="utf-8"))
        dav, att, ddr = _raw_metrics(plan)
        reasons: List[str] = []
        if dav < args.dav_threshold:
            reasons.append("dav")
            reason_counts["dav"] += 1
        if ddr < args.ddr_threshold:
            reasons.append("ddr")
            reason_counts["ddr"] += 1
        if not (att < 0 or att <= args.att_threshold):
            reasons.append("att")
            reason_counts["att"] += 1
        if reasons:
            unmet.append({"uid": uid, "dav": dav, "att": att, "ddr": ddr, "reasons": reasons})

    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(row["uid"] for row in unmet) + ("\n" if unmet else ""), encoding="utf-8")

    chunk_files: List[str] = []
    if args.chunk_dir and args.chunks > 1:
        chunk_dir = _path(args.chunk_dir)
        chunk_dir.mkdir(parents=True, exist_ok=True)
        for index in range(args.chunks):
            rows = unmet[index :: args.chunks]
            path = chunk_dir / f"worker{index + 1}.txt"
            path.write_text("\n".join(row["uid"] for row in rows) + ("\n" if rows else ""), encoding="utf-8")
            chunk_files.append(str(path))

    payload = {
        "splits": args.splits,
        "lang": args.lang,
        "result_dir": str(result_dir),
        "out_file": str(out_file),
        "case_count": len(query_ids),
        "unmet_count": len(unmet),
        "missing_file_count": len(missing_files),
        "missing_files": missing_files[:50],
        "thresholds": {
            "dav": args.dav_threshold,
            "att": args.att_threshold,
            "ddr": args.ddr_threshold,
        },
        "reason_counts": reason_counts,
        "chunk_files": chunk_files,
        "sample": unmet[:20],
    }
    if summary_file:
        summary_file.parent.mkdir(parents=True, exist_ok=True)
        summary_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", required=True)
    parser.add_argument("--lang", default="en", choices=["en", "zh"])
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--out-file", required=True)
    parser.add_argument("--summary-file", default="")
    parser.add_argument("--dav-threshold", type=float, default=4.0)
    parser.add_argument("--att-threshold", type=float, default=15.0)
    parser.add_argument("--ddr-threshold", type=float, default=3.0)
    parser.add_argument("--chunk-dir", default="")
    parser.add_argument("--chunks", type=int, default=1)
    return parser.parse_args()


def _path(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _raw_metrics(plan: Mapping[str, Any]) -> Tuple[float, float, float]:
    helpers = deepcopy(func_dict)
    days = max(1, int(helpers["day_count"](plan)))
    activities = list(helpers["allactivities"](plan))
    attractions = sum(1 for activity in activities if helpers["activity_type"](activity) == "attraction")
    meals = sum(
        1
        for activity in activities
        if helpers["activity_type"](activity) in {"breakfast", "lunch", "dinner"}
    )
    transport_times: List[float] = []
    for activity in activities:
        transports = helpers["activity_transports"](activity)
        if transports != []:
            transport_times.append(float(helpers["innercity_transport_time"](transports)))
    att = sum(transport_times) / len(transport_times) if transport_times else -1.0
    return attractions / float(days), att, meals / float(days)


if __name__ == "__main__":
    main()
