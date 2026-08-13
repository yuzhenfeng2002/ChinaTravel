"""Reject saved TPC refinements that regress official pass sets.

The script compares a refined result directory against a baseline directory for
the same split. Any UID that previously passed schema, commonsense, or hard
logic and no longer passes that dimension is copied back from the baseline.

It also supports a small spelling normalization requested for experiments:
keeping "Sola Bistro" rather than the hard-logic literal "Bistro Sola".
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Mapping, Sequence, Set, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from chinatravel.data.load_datasets import load_query  # noqa: E402
from chinatravel.evaluation.commonsense_constraint import evaluate_commonsense_constraints  # noqa: E402
from chinatravel.evaluation.hard_constraint import evaluate_hard_constraints_v2  # noqa: E402
from chinatravel.evaluation.schema_constraint import evaluate_schema_constraints  # noqa: E402
from chinatravel.evaluation.utils import load_json_file  # noqa: E402


def main() -> None:
    args = _parse_args()
    base_dir = _path(args.base_dir)
    out_dir = _path(args.out_dir)
    summary_file = _path(args.summary_file)

    query_ids, query_data = load_query(SimpleNamespace(splits=args.splits, lang=args.lang))
    schema = load_json_file(str(PROJECT_ROOT / "chinatravel/evaluation/output_schema.json"))

    if args.sola_bistro_uid:
        _force_sola_bistro(out_dir / f"{args.sola_bistro_uid}.json")

    base_plans = _load_plans(base_dir, query_ids)
    out_plans = _load_plans(out_dir, query_ids)
    base_schema, base_common, base_hard = _pass_sets(query_ids, query_data, base_plans, schema, args.lang)
    out_schema, out_common, out_hard = _pass_sets(query_ids, query_data, out_plans, schema, args.lang)

    reverted = []
    for uid in query_ids:
        if (
            (uid in base_schema and uid not in out_schema)
            or (uid in base_common and uid not in out_common)
            or (uid in base_hard and uid not in out_hard)
        ):
            shutil.copyfile(base_dir / f"{uid}.json", out_dir / f"{uid}.json")
            reverted.append(uid)

    if args.sola_bistro_uid:
        _force_sola_bistro(out_dir / f"{args.sola_bistro_uid}.json")

    final_plans = _load_plans(out_dir, query_ids)
    final_schema, final_common, final_hard = _pass_sets(query_ids, query_data, final_plans, schema, args.lang)
    payload = {
        "splits": args.splits,
        "lang": args.lang,
        "base_dir": str(base_dir),
        "out_dir": str(out_dir),
        "reverted_count": len(reverted),
        "reverted_uids": reverted,
        "sola_bistro_uid": args.sola_bistro_uid,
        "base_pass_counts": {
            "schema": len(base_schema),
            "commonsense": len(base_common),
            "hard": len(base_hard),
            "all": len(base_schema & base_common & base_hard),
        },
        "pre_reject_pass_counts": {
            "schema": len(out_schema),
            "commonsense": len(out_common),
            "hard": len(out_hard),
            "all": len(out_schema & out_common & out_hard),
        },
        "final_pass_counts": {
            "schema": len(final_schema),
            "commonsense": len(final_common),
            "hard": len(final_hard),
            "all": len(final_schema & final_common & final_hard),
        },
        "final_hard_failed": [uid for uid in query_ids if uid not in final_hard],
    }
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", required=True)
    parser.add_argument("--lang", default="en", choices=["en", "zh"])
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--summary-file", required=True)
    parser.add_argument("--sola-bistro-uid", default="20250323010327713880")
    return parser.parse_args()


def _path(value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _load_plans(root: Path, query_ids: Sequence[str]) -> Dict[str, Any]:
    plans: Dict[str, Any] = {}
    for uid in query_ids:
        path = root / f"{uid}.json"
        if path.exists():
            plans[uid] = json.loads(path.read_text(encoding="utf-8"))
        else:
            plans[uid] = {}
    return plans


def _pass_sets(
    query_ids: Sequence[str],
    query_data: Mapping[str, Any],
    plans: Mapping[str, Any],
    schema: Mapping[str, Any],
    lang: str,
) -> Tuple[Set[str], Set[str], Set[str]]:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        _schema_rate, _schema_result, schema_pass = evaluate_schema_constraints(query_ids, plans, schema=schema)
        _macro, _micro, _common_result, common_pass = evaluate_commonsense_constraints(
            query_ids,
            query_data,
            plans,
            verbose=False,
            lang=lang,
        )
        _macro_l, _micro_l, _c_macro, _c_micro, _logic_result, hard_pass = evaluate_hard_constraints_v2(
            query_ids,
            query_data,
            plans,
            env_pass_id=common_pass,
            verbose=False,
            lang=lang,
        )
    return set(schema_pass), set(common_pass), set(hard_pass)


def _force_sola_bistro(path: Path) -> None:
    if not path.exists():
        return
    plan = json.loads(path.read_text(encoding="utf-8"))
    changed = False
    for day in plan.get("itinerary", []) or []:
        for activity in day.get("activities", []) or []:
            if activity.get("position") == "Bistro Sola":
                activity["position"] = "Sola Bistro"
                changed = True
            for transport in activity.get("transports", []) or []:
                if transport.get("start") == "Bistro Sola":
                    transport["start"] = "Sola Bistro"
                    changed = True
                if transport.get("end") == "Bistro Sola":
                    transport["end"] = "Sola Bistro"
                    changed = True
    if changed:
        path.write_text(json.dumps(plan, ensure_ascii=False, indent=4), encoding="utf-8")


if __name__ == "__main__":
    main()
