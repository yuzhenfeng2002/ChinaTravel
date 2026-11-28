"""Export a small sample of the official TPC 2026 Phase 2 evaluation queries.

Downloads the public `TPC2026_phase2` / `competition_test` split (100 queries)
from Hugging Face and writes one JSON file per query, keeping the ground-truth
fields (hard_logic_py, ...) for scoring. The harness strips those fields before
planning, so the planner never sees them.

Example:
  python export_phase2_queries.py --n 20 --seed 0 --out ablations/queries
"""

import argparse
import json
import random
from pathlib import Path

LIST_FIELDS = ("hard_logic_py", "hard_logic_nl", "constraint_keys")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=20, help="number of queries; 0 = all 100")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    parser.add_argument("--config", default="TPC2026_phase2")
    parser.add_argument("--split", default="competition_test")
    args = parser.parse_args()

    from datasets import load_dataset

    rows = load_dataset("LAMDA-NeSy/ChinaTravel", args.config, split=args.split).to_list()
    rows.sort(key=lambda row: str(row["uid"]))
    if args.n and args.n < len(rows):
        rows = sorted(random.Random(args.seed).sample(rows, args.n), key=lambda row: str(row["uid"]))

    # Keep only the official Phase 2 input fields plus ground truth for scoring;
    # drop release metadata (tag, constraint_keys, official_phase2_evaluation).
    keep = ("uid", "start_city", "target_city", "days", "people_number",
            "nature_language", "hard_logic_py", "hard_logic_nl")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for row in rows:
        for field in LIST_FIELDS:
            value = row.get(field)
            if isinstance(value, str) and value.strip().startswith("["):
                row[field] = json.loads(value)
        if not isinstance(row.get("hard_logic_py"), list):
            raise SystemExit("uid {} has no usable hard_logic_py".format(row.get("uid")))
        record = {key: row[key] for key in keep if key in row}
        (out / "{}.json".format(row["uid"])).write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print("Wrote {} Phase 2 queries to {}".format(len(rows), out))


if __name__ == "__main__":
    main()
