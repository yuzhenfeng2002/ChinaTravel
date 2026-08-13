# LLM4OR4TPC - TPC 2026 Phase 2 Harness

This package is the self-contained Phase 2 harness for Team **LLM4OR4TPC**.
The organizer starts it from the package root with:

```bash
python agent_env/scripts/solve_script_with_harness.py --method <method> --split <split>
```

The launcher loads every UID configured by the organizer-provided English
split without assuming a query count and writes exactly:

```text
results/<method>/<uid>.json
```

Formal Phase 2 data contain no DSL, answer, ground-truth, or verifier-only
fields. The loader explicitly requests `oracle_translation = false`; as a
defense-in-depth check, `hard_logic`, `hard_logic.py`, `hard_logic_py`, and
`hard_logic_nl` are removed if any local development record contains them.
Planning and repair use only the public query, the supplied travel database,
and deterministic checks. The formal profile enables every contained LLM stage:
conditional constraint parsing, a conservative parser audit, combined
critic/director repair guidance, and the quality-pass director. Each model call
is capped at 15 seconds and 768 output tokens with no retry. Model suggestions
are sanitized, while deterministic scoring and repair retain plan authority.
Gurobi, route MILP, the MILP/global-reselection tool, and post-pass MILP solving
are all forcibly disabled; the non-MILP dynamic-programming planner remains
enabled.
Before writing, a public-data-only gate checks the output schema and
commonsense/environment validity and can restore the best valid earlier plan.

## Runtime guarantees

- Per-query planner budget: 150 seconds.
- Complete-run budget: 17,400 seconds (4 h 50 min).
- Shutdown reserve: 120 seconds.
- Each query runs in a supervised POSIX child process; a stuck planner is
  terminated after its budget plus a five-second handoff allowance.
- Every selected UID receives a JSON result, including timeout/error fallbacks.
- Result files are written atomically.

The competition limit is 5 hours for all 100 queries. The harness uses dynamic
fair-share budgeting when the remaining global time becomes tighter than the
normal per-query budget.

With `resume = true`, a prior result is skipped only after it parses and passes
the output schema. Corrupt or incomplete files are regenerated.

## Query loading

The formal `--split` argument is authoritative and is passed directly to the
latest ChinaTravel local split loader. The split file determines both the UID
list and its size; the method and query count are never hard-coded.

Automatic discovery remains a local-development fallback. It ranks non-empty
directories/splits containing names such as `phase2`, `heldout`, `final`,
`official`, `test`, or `eval`, while refusing to silently use Phase 1 or
`phase2_familiar` development data.

If the evaluation service uses a nonstandard location, set either:

```bash
TPC_QUERY_DIR=/absolute/path/to/query_jsons \
python agent_env/scripts/solve_script_with_harness.py
```

or:

```bash
TPC_SPLIT=<organizer_split_name> \
python agent_env/scripts/solve_script_with_harness.py --method <method> --split <organizer_split_name>
```

The package retains an optional SGLang adapter for development. If explicitly
enabled, its endpoint/model may be overridden with `TPC_LLM_BASE_URL` and
`TPC_LLM_MODEL`; model discovery defaults to the first ID returned by
`GET /v1/models`. The submitted formal profile uses this adapter for the
bounded conditional-parser, parser-audit, repair-guidance, and quality-guidance
calls described above.

## Dependencies

The organizer-provided model stack must remain unchanged. If the lightweight
planning dependencies are not already installed, install:

```bash
python -m pip install -r requirements.txt
```

The submitted `requirements.txt` contains only NumPy, pandas, jsonschema,
geopy, and tqdm; it deliberately does not pin or replace Torch, Transformers,
SGLang, Triton, or FlashInfer.

## Local smoke test

The released familiar examples are development data only. From the package
root, a deterministic one-query smoke test can be run as:

```bash
python agent_env/scripts/solve_script_with_harness.py \
  --query-dir /path/to/TPC_IJCAI_2026_phase2_familiar_100_data/data \
  --limit 1 --no-llm --per-query-timeout 30 \
  --results-root /tmp/llm4or4tpc-smoke-results
```

Logs and the incremental run summary are written under
`agent_env/phase2_logs/<method>/`. They are not part of the official result
layout and can be ignored by the evaluator.
