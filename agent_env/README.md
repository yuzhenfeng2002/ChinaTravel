# ChinaTravel Agent Environment

> Phase 2 submission note: Team LLM4OR4TPC uses
> `agent_env/scripts/solve_script_with_harness.py` as a direct TPCAgent/SGLang
> entry point. The package configuration is in `agent_env/config.toml`, and the
> formal command supplies `--method <method> --split <split>`. See
> `PHASE2_SUBMISSION_README.md`.

This directory wraps the existing ChinaTravel environment for agent runtimes without
modifying the benchmark package. Official running and evaluation scripts such as
`run_exp.py`, `eval_exp.py`, and `eval_tpc.py` remain the source of truth.

## What This Provides

- `agent_env.adapter.ChinaTravelEnvAdapter`: Python API that lazily loads the official
  `WorldEnv` and returns JSON-serializable results.
- `agent_env.cli`: dependency-free command-line interface for one-shot calls and
  interactive terminal use.
- `agent_env.mcp_stdio`: dependency-free stdio MCP-style bridge for agent clients.
- `agent_env.http_server`: dependency-free local HTTP JSON service for other agents or
  scripts.
- `agent_env/SKILL.md`: agent instructions for using the CLI to solve benchmark
  queries.
- `agent_env/scripts/solve_script_with_harness.py`: supervised Phase 2 launcher that
  loads the requested split, runs TPCAgent with the local SGLang model, and writes
  one atomic result per UID.

## Prerequisites

Install the original project requirements and download the official database as usual:

```bash
pip install -r requirements.txt
# unzip the database to chinatravel/environment/database/
```

The wrapper itself can start without those dependencies, but environment tool calls will
return initialization errors until the official prerequisites are present.

## Agent/MCP-Style Usage

Configure the agent client to run:

```bash
python -m agent_env.mcp_stdio
```

The server exposes tools such as:

- `attractions_keys`
- `attractions_select`
- `restaurants_nearby`
- `goto`
- `intercity_transport_select`
- `poi_lat_lon_search`
- `china_travel_load_query`
- `china_travel_world_command`

Prefer the structured tools first. Use `china_travel_world_command` only when an
advanced query needs the original `WorldEnv` command-string surface.

## CLI Usage

List available tools:

```bash
python -m agent_env.cli tools
```

Call a structured tool:

```bash
python -m agent_env.cli call attractions_keys '{"city":"上海"}'
```

Call the original command-string interface:

```bash
python -m agent_env.cli world "attractions_keys('上海')"
```

Start an interactive prompt:

```bash
python -m agent_env.cli
```

Inside the prompt:

```text
tools
splits
call attractions_nearby {"city":"上海","point":"上海迪士尼度假区","topk":5,"dist":5}
world attractions_keys('上海')
quit
```

## Split Harness

Create a local config from the tracked example:

```bash
cp agent_env/config.toml.example agent_env/config.toml
```

The example is the canonical Phase 2 profile: every contained LLM stage is
enabled, all Gurobi/MILP paths are disabled, and the route-aware dynamic
program remains active. The copied local config is ignored by git so local
endpoint or model overrides are not committed accidentally.

The organizer invokes the harness from the package root:

```bash
python agent_env/scripts/solve_script_with_harness.py \
  --method <method> --split <split>
```

The command-line method and split are authoritative. The split determines the
complete UID list and query count; the launcher writes each result to
`results/<method>/<uid>.json` without using verifier-only fields.

For a local no-model smoke test, provide a query directory and small limit:

```bash
python agent_env/scripts/solve_script_with_harness.py \
  --query-dir /path/to/query-jsons --limit 1 --no-llm \
  --per-query-timeout 30 --results-root /tmp/chinatravel-smoke
```

Supported operational overrides include:

```bash
python agent_env/scripts/solve_script_with_harness.py --help
python agent_env/scripts/solve_script_with_harness.py --resume --method <method> --split <split>
python agent_env/scripts/solve_script_with_harness.py --no-llm --limit 1 --split <split>
```

`resume = true` skips only existing files that parse and satisfy the packaged
output schema. Timeouts, exceptions, and invalid candidates produce a minimal
schema-valid fallback, so every selected UID receives a result.

The harness writes:

- the itinerary under `results/<method>/<uid>.json`
- diagnostic traces under `agent_env/phase2_logs/<method>/`
- the incremental summary under `agent_env/phase2_logs/<method>/run_summary.json`

The formal profile calls only the organizer's local OpenAI-compatible SGLang
endpoint. It requires no external credential, Codex, or OpenCode runtime.

## HTTP Usage

Start the local server:

```bash
python -m agent_env.http_server --host 127.0.0.1 --port 8765
```

List tools:

```bash
curl http://127.0.0.1:8765/tools
```

Call a tool:

```bash
curl -X POST http://127.0.0.1:8765/call \
  -H 'Content-Type: application/json' \
  -d '{"tool":"attractions_keys","arguments":{"city":"上海"}}'
```

Call the original command-string interface:

```bash
curl -X POST http://127.0.0.1:8765/world-command \
  -H 'Content-Type: application/json' \
  -d '{"command":"attractions_keys(\"上海\")"}'
```

## Boundary

This wrapper is for environment access and information lookup. It does not replace the
official agent execution or evaluation pipeline. Use the original scripts for benchmark
runs and scoring.
