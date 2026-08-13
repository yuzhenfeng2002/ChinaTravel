#!/usr/bin/env python3
"""TPC 2026 Phase 2 entry point for Team LLM4OR4TPC.

The formal command supplies ``--method`` and ``--split``.  The launcher loads
every UID configured by that split, exposes only public query fields to the
planner, and writes ``results/<method>/<uid>.json``.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import re
import signal
import sys
import time
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.9 local-development fallback.
    import tomli as tomllib
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "agent_env" / "config.toml"
ORACLE_KEYS = {"hard_logic", "hard_logic.py", "hard_logic_py", "hard_logic_nl"}
OUTPUT_OPEN_TAG = "<output>"
OUTPUT_CLOSE_TAG = "</output>"
QUERY_REQUIRED_KEYS = {"uid", "start_city", "target_city", "days", "people_number"}
DISCOVERY_PRUNE = {
    ".git",
    "__pycache__",
    "cache",
    "database",
    "database_en",
    "eval_res",
    "results",
    "runs",
    "tools",
}
DEFAULT_PLANNER_ENV = {
    "TPC_V2_ENABLE": "1",
    # Phase 2 queries must be solved without evaluator/oracle fields.  The
    # deterministic scorer works from the parsed natural-language constraints.
    "TPC_V2_USE_OFFICIAL_EVAL": "0",
    # These legacy flags apply only if the V2 engine fails and the contained
    # fallback path is entered; keep its LLM critic available as well.
    "TPC_ENABLE_REFINEMENT": "1",
    "TPC_ENABLE_LLM_CRITIC": "1",
    "TPC_USE_GUROBI": "0",
    "TPC_V2_USE_GUROBI": "0",
    "TPC_V2_USE_ROUTE_MILP": "0",
    "TPC_V2_ENABLE_MILP_TOOL": "0",
    "TPC_V2_USE_DP": "1",
    # Every LLM stage is enabled: the conditional constraint parser, parser
    # auditor, combined critic/director repair guidance, and quality-pass
    # director. The model client has a 15-second call timeout, no retries, and
    # a 768-token cap so deterministic planning retains most of the supervised
    # per-query budget.
    "TPC_V2_ENABLE_LLM_CRITIC": "1",
    "TPC_V2_ENABLE_LLM_DIRECTOR": "1",
    "TPC_V2_ENABLE_LLM_PARSER_AUDIT": "1",
    "TPC_V2_MAX_ROUNDS": "2",
    "TPC_V2_PATIENCE": "2",
    "TPC_V2_TOP_K": "4",
    "TPC_V2_ENABLE_QUALITY_ENRICHMENT": "1",
    "TPC_V2_QUALITY_TARGET_DAV": "4.0",
    "TPC_V2_QUALITY_TARGET_DDR": "3.0",
    "TPC_V2_QUALITY_TARGET_ATT_MINUTES": "15.0",
    "TPC_V2_QUALITY_PASSES": "2",
    "TPC_V2_QUALITY_USE_LLM_DIRECTOR": "1",
    "TPC_V2_QUALITY_USE_LOCAL_SEARCH": "1",
    "TPC_V2_QUALITY_LOCAL_SEARCH_MAX_NEIGHBORS": "64",
    "TPC_V2_QUALITY_LOCAL_SEARCH_MAX_STARTS": "8",
    "TPC_V2_QUALITY_LOCAL_SEARCH_SUBROUNDS": "1",
    "TPC_V2_QUALITY_USE_MILP": "0",
    "TPC_V2_QUALITY_EXPAND_POOL": "1",
    "TPC_V2_QUALITY_EXPAND_TOP_K": "24",
    "TPC_V2_ENABLE_VISIBLE_ENV_GATE": "1",
    "TPC_V2_VISIBLE_ENV_GATE_MAX_CANDIDATES": "24",
    "TPC_V2_TRACE_LLM_SUPERVISION": "0",
}

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@dataclass
class QuerySource:
    label: str
    queries: List[Dict[str, Any]]
    score: int = 0


class QueryTimedOut(TimeoutError):
    pass


class DummyLLM:
    """Explicit no-op model used only by local ``--no-llm`` smoke tests."""

    name = "EmptyLLM"

    def __call__(self, messages: Any, one_line: bool = True, json_mode: bool = False) -> str:
        return "{}" if json_mode else ""


def build_prompt(
    split: str,
    uid: str,
    query: Dict[str, Any],
    tool_python: str,
    lang: str,
) -> str:
    """Compatibility helper retained from the organizer harness example."""

    query_text = json.dumps(visible_query(query), ensure_ascii=False, indent=2)
    cli_python = "{} -m agent_env.cli --lang {}".format(tool_python, normalize_lang(lang))
    return """You are solving one ChinaTravel benchmark query.

Use the local CLI API to gather exact environment facts. Run commands from:
{project_root}

Important commands:
- {cli_python} tools
- {cli_python} call attractions_keys '{{"city":"<target_city>"}}'
- {cli_python} call restaurants_keys '{{"city":"<target_city>"}}'
- {cli_python} call accommodations_keys '{{"city":"<target_city>"}}'

Return only a valid itinerary JSON object between {open_tag} and {close_tag}.

Split: {split}
UID: {uid}
Visible query:
{query_text}
""".format(
        project_root=PROJECT_ROOT,
        cli_python=cli_python,
        open_tag=OUTPUT_OPEN_TAG,
        close_tag=OUTPUT_CLOSE_TAG,
        split=split,
        uid=uid,
        query_text=query_text,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the LLM4OR4TPC Phase 2 harness.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--query-dir", default=None, help="Explicit directory containing query JSON files.")
    parser.add_argument("--split", default=None, help="Explicit local split name; use 'auto' for discovery.")
    parser.add_argument("--method", default=None)
    parser.add_argument("--results-root", default=None)
    parser.add_argument("--limit", type=int, default=None, help="Local smoke-test limit only.")
    parser.add_argument("--per-query-timeout", type=float, default=None)
    parser.add_argument("--global-timeout", type=float, default=None)
    parser.add_argument("--resume", action="store_true", default=None)
    parser.add_argument("--no-resume", action="store_false", dest="resume")
    parser.add_argument("--no-llm", action="store_true", help="Disable all SGLang calls for local smoke tests.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = read_config(Path(args.config))
    run_config = section(config, "run")
    model_config = section(config, "model")
    planner_config = section(config, "planner")

    lang = normalize_lang(choose(None, run_config.get("lang"), "en"))
    method = safe_component(str(choose(args.method, run_config.get("method"), "LLM4OR4TPC")))
    per_query_timeout = max(10.0, float(choose(args.per_query_timeout, run_config.get("per_query_timeout_seconds"), 150.0)))
    global_timeout = max(per_query_timeout, float(choose(args.global_timeout, run_config.get("global_timeout_seconds"), 17400.0)))
    shutdown_buffer = max(15.0, float(choose(None, run_config.get("shutdown_buffer_seconds"), 120.0)))
    resume = bool(choose(args.resume, run_config.get("resume"), False))

    results_root = resolve_path(str(choose(args.results_root, run_config.get("results_root"), "results")))
    result_dir = results_root / method
    log_dir = resolve_path(str(choose(None, run_config.get("log_dir"), "agent_env/phase2_logs"))) / method
    result_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    configure_model(model_config)
    configure_planner(planner_config, no_llm=args.no_llm)

    split = str(choose(args.split, os.environ.get("TPC_SPLIT"), run_config.get("split") or "auto"))
    if args.query_dir:
        explicit_query_dir = args.query_dir
    elif args.split is not None and str(args.split).strip().lower() != "auto":
        # The organizers' explicit --split must not be shadowed by a stale host
        # variable or packaged development setting.
        explicit_query_dir = ""
    else:
        explicit_query_dir = choose(
            None, os.environ.get("TPC_QUERY_DIR"), run_config.get("query_dir")
        )
    source = select_query_source(
        query_dir=str(explicit_query_dir or ""),
        split=split,
        lang=lang,
    )
    queries = source.queries
    if args.limit is not None:
        queries = queries[: max(0, args.limit)]
    if not queries:
        raise RuntimeError("The selected query source is empty.")
    print(
        "LLM4OR4TPC harness: source={} queries={} method={} per_query_timeout={}s global_timeout={}s".format(
            source.label, len(queries), method, int(per_query_timeout), int(global_timeout)
        ),
        flush=True,
    )

    llm = DummyLLM() if args.no_llm else build_llm(model_config)
    agent = build_agent(llm, lang=lang, log_dir=log_dir, timeout=per_query_timeout)
    output_schema = load_output_schema()

    started = time.monotonic()
    rows: List[Dict[str, Any]] = []
    for index, full_query in enumerate(queries):
        uid = str(full_query.get("uid") or "").strip()
        if not uid:
            raise RuntimeError("A selected query has no uid: {}".format(full_query))
        result_path = result_dir / "{}.json".format(uid)
        if resume and valid_existing_result(result_path, output_schema):
            rows.append({"uid": uid, "status": "skipped_existing", "elapsed_seconds": 0.0})
            continue

        remaining_count = len(queries) - index
        elapsed_total = time.monotonic() - started
        remaining_total = global_timeout - shutdown_buffer - elapsed_total
        if remaining_total <= 2.0:
            plan = minimal_plan(full_query)
            atomic_write_json(result_path, plan)
            rows.append({"uid": uid, "status": "global_deadline_fallback", "elapsed_seconds": 0.0})
            continue

        fair_share = max(10.0, remaining_total / max(1, remaining_count))
        query_timeout = min(per_query_timeout, fair_share)
        agent.total_time_limit = query_timeout
        visible = visible_query(full_query)
        query_started = time.monotonic()
        status = "ok"
        error = ""
        try:
            success, candidate = run_agent_with_timeout(
                agent,
                visible,
                uid,
                wall_seconds=query_timeout + 5.0,
            )
            plan = dict(candidate) if isinstance(candidate, Mapping) else minimal_plan(visible)
            if not success:
                status = "agent_unsuccessful"
        except QueryTimedOut as exc:
            plan = minimal_plan(visible)
            status = "timeout_fallback"
            error = str(exc)
        except Exception as exc:
            plan = minimal_plan(visible)
            status = "exception_fallback"
            error = "{}: {}".format(type(exc).__name__, exc)

        schema_ok = validate_plan(plan, output_schema)
        if not schema_ok:
            error = (error + "; " if error else "") + "agent plan failed output schema"
            plan = minimal_plan(visible)
            status = "schema_fallback"
            schema_ok = validate_plan(plan, output_schema)
        atomic_write_json(result_path, plan)

        row = {
            "uid": uid,
            "status": status,
            "schema_ok": schema_ok,
            "elapsed_seconds": round(time.monotonic() - query_started, 3),
            "timeout_seconds": round(query_timeout, 3),
        }
        if error:
            row["error"] = error
        rows.append(row)
        print(
            "[{}/{}] uid={} status={} elapsed={:.1f}s".format(
                index + 1, len(queries), uid, status, row["elapsed_seconds"]
            ),
            flush=True,
        )
        atomic_write_json(
            log_dir / "run_summary.json",
            summary(source, method, rows, started, len(queries)),
        )

    final_summary = summary(source, method, rows, started, len(queries))
    atomic_write_json(log_dir / "run_summary.json", final_summary)
    print(
        "Completed {} result files in {:.1f}s; fallbacks={}".format(
            len(rows), final_summary["elapsed_seconds"], final_summary["fallback_count"]
        ),
        flush=True,
    )
    return 0


def read_config(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("rb") as handle:
        value = tomllib.load(handle)
    return value if isinstance(value, dict) else {}


def section(config: Mapping[str, Any], name: str) -> Dict[str, Any]:
    value = config.get(name, {})
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("Config section [{}] must be a table.".format(name))
    return dict(value)


def choose(cli_value: Any, config_value: Any, default: Any) -> Any:
    if cli_value is not None and cli_value != "":
        return cli_value
    if config_value is not None and config_value != "":
        return config_value
    return default


def normalize_lang(value: Any) -> str:
    lang = str(value or "en").strip().lower()
    if lang not in {"en", "zh"}:
        raise ValueError("ChinaTravel language must be 'zh' or 'en'.")
    return lang


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def safe_component(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip()).strip("._")
    return cleaned or "LLM4OR4TPC"


def configure_model(config: Mapping[str, Any]) -> None:
    mapping = {
        "base_url": "TPC_LLM_BASE_URL",
        "model": "TPC_LLM_MODEL",
        "api_key": "TPC_LLM_API_KEY",
        "timeout_seconds": "TPC_LLM_TIMEOUT",
        "max_retries": "TPC_LLM_MAX_RETRIES",
        "max_tokens": "TPC_LLM_MAX_TOKENS",
    }
    for key, env_name in mapping.items():
        value = config.get(key)
        if value is not None and str(value) != "":
            os.environ.setdefault(env_name, str(value))


def configure_planner(config: Mapping[str, Any], no_llm: bool = False) -> None:
    host_environment = set(os.environ)
    for name, value in DEFAULT_PLANNER_ENV.items():
        os.environ.setdefault(name, value)
    for name, value in config.items():
        env_name = name if str(name).startswith("TPC_") else "TPC_{}".format(str(name).upper())
        if env_name not in host_environment:
            os.environ[env_name] = bool_text(value)
    # Never permit host settings to reactivate the Phase 1 oracle-backed
    # evaluator or any Gurobi/MILP path inside the submitted Phase 2 planner.
    os.environ["TPC_V2_USE_OFFICIAL_EVAL"] = "0"
    for name in (
        "TPC_USE_GUROBI",
        "TPC_V2_USE_GUROBI",
        "TPC_V2_USE_ROUTE_MILP",
        "TPC_V2_ENABLE_MILP_TOOL",
        "TPC_V2_QUALITY_USE_MILP",
    ):
        os.environ[name] = "0"
    if no_llm:
        for name in (
            "TPC_ENABLE_LLM_CRITIC",
            "TPC_V2_ENABLE_LLM_CRITIC",
            "TPC_V2_ENABLE_LLM_DIRECTOR",
            "TPC_V2_ENABLE_LLM_PARSER_AUDIT",
            "TPC_V2_QUALITY_USE_LLM_DIRECTOR",
        ):
            os.environ[name] = "0"


def bool_text(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    return str(value)


def build_llm(config: Mapping[str, Any]) -> Any:
    from chinatravel.agent.tpc_agent.tpc_llm import SGLangLLM

    return SGLangLLM(
        base_url=str(os.environ.get("TPC_LLM_BASE_URL") or config.get("base_url") or "http://127.0.0.1:30000/v1"),
        model=str(os.environ.get("TPC_LLM_MODEL") or config.get("model") or "auto"),
        api_key=str(os.environ.get("TPC_LLM_API_KEY") or config.get("api_key") or "EMPTY"),
        timeout=float(os.environ.get("TPC_LLM_TIMEOUT") or config.get("timeout_seconds") or 45.0),
        max_retries=int(
            os.environ.get("TPC_LLM_MAX_RETRIES")
            if os.environ.get("TPC_LLM_MAX_RETRIES") is not None
            else config.get("max_retries", 1)
        ),
        max_tokens=int(os.environ.get("TPC_LLM_MAX_TOKENS") or config.get("max_tokens") or 2048),
    )


def build_agent(llm: Any, lang: str, log_dir: Path, timeout: float) -> Any:
    from chinatravel.agent.tpc_agent.tpc_agent import TPCAgent
    from chinatravel.environment.world_env import WorldEnv

    return TPCAgent(
        env=WorldEnv(lang=lang),
        backbone_llm=llm,
        cache_dir=str(log_dir),
        log_dir=str(log_dir),
        debug=False,
        lang=lang,
        timeout=timeout,
    )


def select_query_source(query_dir: str, split: str, lang: str) -> QuerySource:
    if query_dir:
        source = load_query_directory(resolve_path(query_dir), label="query-dir:{}".format(query_dir))
        return source
    if split and split.lower() != "auto":
        return load_split(split, lang)

    candidates: List[QuerySource] = []
    for path in discovery_roots():
        candidates.extend(discover_query_directories(path))
    candidates.extend(discover_split_files(lang))
    candidates = [candidate for candidate in candidates if candidate.queries]
    if not candidates:
        raise RuntimeError(
            "Could not discover an organizer-injected held-out query set. "
            "Pass --split with the organizer split name or set TPC_QUERY_DIR."
        )
    candidates.sort(
        key=lambda item: (item.score, len(item.queries), item.label), reverse=True
    )
    top = candidates[0]
    if top.score < 0:
        raise RuntimeError(
            "Only development/familiar query sets were found; refusing to evaluate the wrong data. "
            "Set TPC_QUERY_DIR or TPC_SPLIT explicitly."
        )
    return top


def discovery_roots() -> List[Path]:
    roots = [
        PROJECT_ROOT / "chinatravel" / "data" / "en",
        PROJECT_ROOT / "chinatravel" / "environment",
        PROJECT_ROOT / "data",
        PROJECT_ROOT / "evaluation_data",
        PROJECT_ROOT / "agent_env" / "data",
    ]
    extra = os.environ.get("TPC_QUERY_ROOTS", "")
    roots.extend(Path(value) for value in extra.split(os.pathsep) if value.strip())
    unique: List[Path] = []
    seen = set()
    for root in roots:
        resolved = root.resolve() if root.exists() else root
        if str(resolved) not in seen:
            seen.add(str(resolved))
            unique.append(root)
    return unique


def discover_query_directories(root: Path) -> List[QuerySource]:
    if not root.exists() or not root.is_dir():
        return []
    sources: List[QuerySource] = []
    for current, dirs, files in os.walk(root):
        dirs[:] = [name for name in dirs if name not in DISCOVERY_PRUNE and not name.startswith(".")]
        json_files = [Path(current) / name for name in files if name.endswith(".json")]
        if not json_files:
            continue
        queries = load_query_files(json_files)
        if not queries:
            continue
        label = "directory:{}".format(Path(current))
        sources.append(QuerySource(label=label, queries=queries, score=source_score(label)))
    return sources


def discover_split_files(lang: str) -> List[QuerySource]:
    split_root = PROJECT_ROOT / "chinatravel" / "evaluation" / "default_splits"
    if not split_root.exists():
        return []
    sources: List[QuerySource] = []
    for path in split_root.glob("*.txt"):
        ids = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not ids:
            continue
        try:
            source = load_split(path.stem, lang)
        except Exception:
            continue
        source.score = source_score(source.label)
        if source.queries:
            sources.append(source)
    return sources


def source_score(label: str) -> int:
    text = label.casefold()
    score = 0
    if "phase2" in text or "phase_2" in text:
        score += 100
    if any(token in text for token in ("heldout", "held_out", "final", "official", "private")):
        score += 80
    if any(token in text for token in ("test", "eval")):
        score += 40
    if any(token in text for token in ("familiar", "development", "example", "sample")):
        score -= 300
    if "phase1" in text or "phase_1" in text:
        score -= 200
    return score


def load_query_directory(path: Path, label: Optional[str] = None) -> QuerySource:
    if not path.exists() or not path.is_dir():
        raise FileNotFoundError("Query directory does not exist: {}".format(path))
    files = sorted(path.glob("*.json"))
    if not files:
        files = sorted(path.rglob("*.json"))
    queries = load_query_files(files)
    return QuerySource(label=label or "directory:{}".format(path), queries=queries, score=source_score(str(path)))


def load_query_files(paths: Iterable[Path]) -> List[Dict[str, Any]]:
    queries: List[Dict[str, Any]] = []
    seen = set()
    for path in sorted(paths):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not is_query(value):
            continue
        uid = str(value.get("uid") or "").strip()
        if uid in seen:
            continue
        seen.add(uid)
        queries.append(dict(value))
    return queries


def is_query(value: Any) -> bool:
    return isinstance(value, dict) and QUERY_REQUIRED_KEYS.issubset(value) and bool(
        value.get("nature_language") or value.get("natural_language") or value.get("query")
    )


def load_split(split: str, lang: str) -> QuerySource:
    from chinatravel.data.load_datasets import load_query

    query_ids, query_data = load_query(
        SimpleNamespace(splits=split, oracle_translation=False, lang=lang)
    )
    missing = [uid for uid in query_ids if uid not in query_data]
    if missing:
        raise RuntimeError(
            "Split {!r} did not resolve {} configured UID(s): {}".format(
                split, len(missing), ", ".join(missing[:5])
            )
        )
    queries = [visible_query(dict(query_data[uid])) for uid in query_ids]
    return QuerySource(label="split:{}".format(split), queries=queries, score=source_score(split))


def visible_query(query: Mapping[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in query.items() if key not in ORACLE_KEYS}


def minimal_plan(query: Mapping[str, Any]) -> Dict[str, Any]:
    try:
        days = max(1, int(query.get("days") or 1))
    except (TypeError, ValueError):
        days = 1
    try:
        people = max(1, int(query.get("people_number") or 1))
    except (TypeError, ValueError):
        people = 1
    return {
        "people_number": people,
        "start_city": str(query.get("start_city") or ""),
        "target_city": str(query.get("target_city") or ""),
        "itinerary": [{"day": day, "activities": []} for day in range(1, days + 1)],
    }


def load_output_schema() -> Dict[str, Any]:
    path = PROJECT_ROOT / "chinatravel" / "evaluation" / "output_schema.json"
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_one(
    split: str,
    uid: str,
    query: Dict[str, Any],
    plan: Dict[str, Any],
    lang: str,
) -> Dict[str, Any]:
    """Evaluate one local sample using the latest organizer interfaces.

    The formal Phase 2 launcher never calls this helper and never receives
    verifier fields.  It remains available for organizer compatibility tests
    and explicit local validation against released examples.
    """

    from chinatravel.evaluation.commonsense_constraint import evaluate_commonsense_constraints
    from chinatravel.evaluation.hard_constraint import evaluate_hard_constraints_v2
    from chinatravel.evaluation.schema_constraint import evaluate_schema_constraints
    from chinatravel.evaluation.utils import load_json_file

    query_index = [uid]
    query_data = {uid: query}
    result_data = {uid: plan}
    schema = load_json_file(
        str(PROJECT_ROOT / "chinatravel" / "evaluation" / "output_schema.json")
    )
    schema_rate, schema_rows, schema_pass = evaluate_schema_constraints(
        query_index, result_data, schema=schema
    )
    common_macro, common_micro, common_rows, common_pass = evaluate_commonsense_constraints(
        query_index, query_data, result_data, verbose=False, lang=normalize_lang(lang)
    )
    (
        logic_macro,
        logic_micro,
        conditional_logic_macro,
        conditional_logic_micro,
        logic_rows,
        logic_pass,
    ) = evaluate_hard_constraints_v2(
        query_index,
        query_data,
        result_data,
        env_pass_id=common_pass,
        verbose=False,
        lang=normalize_lang(lang),
    )
    return {
        "split": split,
        "uid": uid,
        "schema_pass": uid in schema_pass,
        "commonsense_pass": uid in common_pass,
        "logical_pass": uid in logic_pass,
        "all_pass": uid in set(schema_pass) & set(common_pass) & set(logic_pass),
        "schema_rate": schema_rate,
        "commonsense_micro": common_micro,
        "commonsense_macro": common_macro,
        "logical_micro": logic_micro,
        "logical_macro": logic_macro,
        "conditional_logical_micro": conditional_logic_micro,
        "conditional_logical_macro": conditional_logic_macro,
        "schema_details": schema_rows.to_dict(orient="records"),
        "commonsense_details": common_rows.to_dict(orient="records"),
        "logical_details": logic_rows.to_dict(orient="records"),
    }


def validate_plan(plan: Mapping[str, Any], schema: Mapping[str, Any]) -> bool:
    try:
        from jsonschema import validate
    except ImportError:
        return _structurally_valid_plan(plan)
    try:
        validate(instance=plan, schema=schema)
    except Exception:
        return False
    return True


def valid_existing_result(path: Path, schema: Mapping[str, Any]) -> bool:
    if not path.is_file():
        return False
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    return isinstance(value, Mapping) and validate_plan(value, schema)


def _structurally_valid_plan(plan: Mapping[str, Any]) -> bool:
    if not isinstance(plan, Mapping):
        return False
    if not {"people_number", "start_city", "target_city", "itinerary"}.issubset(plan):
        return False
    if not isinstance(plan.get("people_number"), int) or not isinstance(plan.get("itinerary"), list):
        return False
    for day in plan.get("itinerary") or []:
        if not isinstance(day, Mapping) or not isinstance(day.get("day"), int) or not isinstance(day.get("activities"), list):
            return False
    return True


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(".{}.tmp".format(path.name))
    temp_path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=json_default),
        encoding="utf-8",
    )
    os.replace(temp_path, path)


def json_default(value: Any) -> Any:
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return str(value)


def summary(
    source: QuerySource,
    method: str,
    rows: Sequence[Mapping[str, Any]],
    started: float,
    selected_count: int,
) -> Dict[str, Any]:
    fallback_statuses = {
        "global_deadline_fallback",
        "timeout_fallback",
        "exception_fallback",
        "schema_fallback",
    }
    return {
        "team": "LLM4OR4TPC",
        "method": method,
        "source": source.label,
        "selected_queries": selected_count,
        "completed_rows": len(rows),
        "fallback_count": sum(1 for row in rows if row.get("status") in fallback_statuses),
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "rows": list(rows),
    }


def run_agent_with_timeout(
    agent: Any,
    query: Mapping[str, Any],
    uid: str,
    wall_seconds: float,
) -> Tuple[bool, Any]:
    """Run one query in a supervised child process when ``fork`` is available.

    Several environment helpers catch broad exceptions, so an in-process alarm
    cannot reliably enforce a hard deadline.  The Phase 2 host is Debian, where
    ``fork`` lets the parent terminate a stuck query without serializing the
    loaded travel database or model client.
    """

    if "fork" not in multiprocessing.get_all_start_methods():
        with wall_timeout(wall_seconds):
            return agent.run(dict(query), prob_idx=uid, oralce_translation=False)

    context = multiprocessing.get_context("fork")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(
        target=_agent_worker,
        args=(receiver, sender, agent, dict(query), uid),
        name="llm4or4tpc-{}".format(safe_component(uid)[:48]),
        daemon=True,
    )
    process.start()
    sender.close()
    deadline = time.monotonic() + max(0.1, float(wall_seconds))
    payload: Optional[Mapping[str, Any]] = None
    try:
        while time.monotonic() < deadline:
            remaining = max(0.0, deadline - time.monotonic())
            try:
                if receiver.poll(min(0.2, remaining)):
                    value = receiver.recv()
                    payload = value if isinstance(value, Mapping) else None
                    break
            except (EOFError, OSError):
                break
            if not process.is_alive():
                break
    finally:
        receiver.close()

    if payload is None:
        timed_out = process.is_alive()
        if timed_out:
            _stop_process(process)
            _close_process(process)
            raise QueryTimedOut("query exceeded {:.1f}s process timeout".format(wall_seconds))
        process.join(timeout=0.2)
        exitcode = process.exitcode
        _close_process(process)
        if exitcode not in (0, None):
            raise RuntimeError("planner child exited with code {}".format(exitcode))
        raise RuntimeError("planner child exited without returning a result")

    process.join(timeout=2.0)
    if process.is_alive():
        _stop_process(process)
    _close_process(process)
    if payload.get("kind") == "error":
        raise RuntimeError(str(payload.get("error") or "planner child failed"))
    return bool(payload.get("success")), payload.get("candidate")


def _agent_worker(
    receiver: Any,
    sender: Any,
    agent: Any,
    query: Mapping[str, Any],
    uid: str,
) -> None:
    receiver.close()
    try:
        success, candidate = agent.run(
            dict(query),
            prob_idx=uid,
            oralce_translation=False,
        )
        sender.send(
            {
                "kind": "result",
                "success": bool(success),
                "candidate": candidate,
            }
        )
    except BaseException as exc:
        try:
            sender.send(
                {
                    "kind": "error",
                    "error": "{}: {}".format(type(exc).__name__, exc),
                }
            )
        except Exception:
            pass
    finally:
        sender.close()


def _stop_process(process: Any) -> None:
    if process.is_alive():
        process.terminate()
        process.join(timeout=2.0)
    if process.is_alive() and hasattr(process, "kill"):
        process.kill()
        process.join(timeout=2.0)


def _close_process(process: Any) -> None:
    try:
        process.close()
    except (OSError, ValueError):
        pass


@contextmanager
def wall_timeout(seconds: float) -> Iterator[None]:
    if not hasattr(signal, "SIGALRM") or not hasattr(signal, "setitimer"):
        yield
        return

    def handle_timeout(signum: int, frame: Any) -> None:
        raise QueryTimedOut("query exceeded {:.1f}s wall timeout".format(seconds))

    previous_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, handle_timeout)
    delay = max(0.1, float(seconds))
    # Some environment/database helpers defensively catch ``Exception``.  A
    # one-shot alarm can therefore be swallowed deep in a lookup.  Once the
    # deadline is reached, repeat the alarm until the query context unwinds.
    repeat = min(1.0, max(0.1, delay / 20.0))
    previous_timer = signal.setitimer(signal.ITIMER_REAL, delay, repeat)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, previous_timer[0], previous_timer[1])
        signal.signal(signal.SIGALRM, previous_handler)


if __name__ == "__main__":
    raise SystemExit(main())
