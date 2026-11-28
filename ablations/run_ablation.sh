#!/usr/bin/env bash
# LLM4OR4TPC ablation on the merged code, with DeepSeek as the LLM.
#
# Run from zsh:
#   export DEEPSEEK_API_KEY='<your key>'
#   bash ~/Documents/GitHub/ChinaTravel/ablations/run_ablation.sh          (git repo)
#   bash ~/Documents/GitHub/ChinaTravel-merged/ablations/run_ablation.sh   (unzipped package, no git)
#
# Optional overrides: N_QUERIES=20 (default: all 100)  MODEL=deepseek-flash  CONFIGS="full no_llm ..."
#                     DEEPSEEK_THINKING=disabled (default; matches the formal non-thinking profile) or enabled
#                     BASELINES="ReAct LLMNeSy" (repo agents; BASELINES="" to skip)
#                     BASELINE_TIMEOUT=180 (seconds per query = 5 h / 100 queries)
#
# What it does (your main checkout and branch are not touched):
#   1. uses the unzipped merged-code package as is, or creates a git worktree of the
#      merge-upstream branch next to your repo
#   2. uses the active conda env / virtualenv (or $PYTHON); builds a .venv only if none is active
#   3. downloads the official sandbox (database_en and database) from Hugging Face
#   4. exports the official Phase 2 evaluation queries (all 100 by default, with ground truth)
#   5. runs each configuration through the formal harness (DP reselection off),
#      and the repo's own baseline agents on the same queries (no oracle input)
#   6. scores every configuration with the official TPC metrics (summary + per-query CSV)
set -euo pipefail

# The kit is the folder this script lives in; REPO is its parent.
KIT="${KIT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
REPO="${REPO:-$(dirname "$KIT")}"
MARKER="MERGED_CODE_VERSION"   # present in the plain-folder (no git) package of the merged code
if [ -z "${WT:-}" ]; then
  if [ -f "$REPO/$MARKER" ]; then
    WT="$REPO"                                   # plain folder of the merged code: run in place
  else
    WT="$(dirname "$REPO")/ChinaTravel-merged"   # git repo: make a worktree next to it
  fi
fi
N_QUERIES="${N_QUERIES:-0}"   # 0 = the full 100-query competition_test set
MODEL="${MODEL:-deepseek-flash}"
export DEEPSEEK_THINKING="${DEEPSEEK_THINKING-disabled}"
BASE_URL="${BASE_URL:-https://api.deepseek.com}"
CONFIGS="${CONFIGS:-full no_auditor no_llm no_repair_loop no_quality}"
BASELINES="${BASELINES-ReAct LLMNeSy}"
BASELINE_TIMEOUT="${BASELINE_TIMEOUT:-180}"
if [ "$N_QUERIES" = "0" ]; then TAG="all"; else TAG="n$N_QUERIES"; fi
QDIR="ablations/queries_$TAG"   # separate folders per sample size

: "${DEEPSEEK_API_KEY:?Set DEEPSEEK_API_KEY first: export DEEPSEEK_API_KEY='<your key>'}"

echo "== 1/6 merged code: $WT"
if [ -f "$WT/$MARKER" ]; then
  echo "Plain folder (no git), merged code version: $(head -n 1 "$WT/$MARKER")"
else
  if ! git -C "$REPO" rev-parse --git-dir >/dev/null 2>&1; then
    echo "ERROR: $REPO has neither the merged code package ($MARKER) nor a .git folder,"
    echo "so the merged code cannot be found. Either unzip ChinaTravel-merged.zip and run"
    echo "  bash <that folder>/ablations/run_ablation.sh"
    echo "or copy the whole repo including .git:"
    echo "  cd ~/Documents/GitHub && ditto -c -k --keepParent ChinaTravel ChinaTravel.zip"
    exit 1
  fi
  if ! git -C "$REPO" rev-parse --verify -q merge-upstream >/dev/null; then
    echo "ERROR: branch merge-upstream not found in $REPO (git -C \"$REPO\" branch lists the branches)."
    exit 1
  fi
  if [ -d "$WT" ] && ! git -C "$WT" rev-parse --git-dir >/dev/null 2>&1; then
    echo "ERROR: $WT exists but is not a git worktree (e.g. copied from another Mac)."
    echo "Move it aside and rerun:  mv \"$WT\" \"$WT.old\""
    exit 1
  fi
  if [ ! -d "$WT" ]; then
    git -C "$REPO" worktree prune
    git -C "$REPO" worktree add "$WT" merge-upstream
  fi
  git -C "$WT" log --oneline -1
fi
cd "$WT"
if [ -f "$REPO/agent_env/config.toml" ] && [ ! -f agent_env/config.toml ]; then
  cp "$REPO/agent_env/config.toml" agent_env/config.toml
fi
mkdir -p ablations
if [ "$(cd "$KIT" && pwd -P)" != "$(cd ablations && pwd -P)" ]; then
  cp "$KIT/score_ablation.py" "$KIT/export_phase2_queries.py" "$KIT/run_baseline.py" "$KIT/harness_launch.py" ablations/
fi

echo "== 2/6 python environment"
# Use, in order: $PYTHON if set; the active conda env / virtualenv; else build .venv.
if [ -n "${PYTHON:-}" ]; then
  PY="$PYTHON"
elif [ -n "${CONDA_PREFIX:-}" ] || [ -n "${VIRTUAL_ENV:-}" ]; then
  PY="$(command -v python)"
else
  if [ ! -x .venv/bin/python ]; then
    if command -v uv >/dev/null 2>&1; then
      uv venv --python 3.12 .venv
      uv pip install --python .venv/bin/python -r requirements.txt
    elif command -v python3.12 >/dev/null 2>&1; then
      python3.12 -m venv .venv
      .venv/bin/python -m pip install -q -r requirements.txt
    else
      echo "ERROR: no Python environment. Activate one (e.g. conda activate chinatravel) and rerun."
      exit 1
    fi
  fi
  PY="$WT/.venv/bin/python"
fi
echo "Python: $PY ($("$PY" -c 'import sys; print(sys.version.split()[0])'))"
# Check the packages this run imports; print one pip command for anything missing.
NEED="numpy:numpy pandas:pandas jsonschema:jsonschema geopy:geopy geographiclib:geographiclib tqdm:tqdm datasets:datasets"
if [ -n "$BASELINES" ]; then NEED="$NEED openai:openai sklearn:scikit-learn fuzzywuzzy:fuzzywuzzy"; fi
cat > ablations/.check_env.py <<'PYCHECK'
import importlib, sys
missing = []
for pair in sys.argv[1:]:
    module, package = pair.split(":")
    try:
        importlib.import_module(module)
    except Exception:
        missing.append(package)
if sys.version_info < (3, 11):
    try:
        import tomli  # the harness reads its config with tomllib (3.11+) or tomli
    except Exception:
        missing.append("tomli")
print(" ".join(missing))
PYCHECK
MISSING="$("$PY" ablations/.check_env.py $NEED)"
if [ -n "$MISSING" ]; then
  echo "ERROR: missing packages in this Python environment: $MISSING"
  echo "Install them, then rerun:"
  echo "  \"$PY\" -m pip install $MISSING"
  exit 1
fi
echo "All required packages found."

echo "== 3/6 official sandbox (English + Chinese: the evaluator and LLMNeSy load both)"
SANDBOX_BASE="https://huggingface.co/datasets/LAMDA-NeSy/ChinaTravel-Sandbox/resolve/main/raw"
for pair in "en:database_en" "zh:database"; do
  lang="${pair%%:*}"; dir="${pair#*:}"
  if [ ! -d "chinatravel/environment/$dir" ]; then
    curl -fL --retry 3 -o "chinatravel/environment/sandbox_$lang.zip" "$SANDBOX_BASE/ChinaTravel_sandbox_$lang.zip"
    unzip -q -o "chinatravel/environment/sandbox_$lang.zip" -d chinatravel/environment/
  fi
  if [ ! -f "chinatravel/environment/$dir/accommodations/beijing/accommodations.csv" ]; then
    echo "ERROR: chinatravel/environment/$dir is incomplete after download."; exit 1
  fi
done
ls -d chinatravel/environment/database chinatravel/environment/database_en

echo "== 4/6 Phase 2 queries ($TAG)"
if [ ! -d "$QDIR" ] || [ -z "$(ls -A "$QDIR" 2>/dev/null)" ]; then
  "$PY" ablations/export_phase2_queries.py --n "$N_QUERIES" --seed 0 --out "$QDIR"
fi
ls "$QDIR" | wc -l

echo "== 5/6 DeepSeek check (model: $MODEL, thinking: ${DEEPSEEK_THINKING:-model default})"
MODELS_JSON="$(curl -fsS "$BASE_URL/models" -H "Authorization: Bearer $DEEPSEEK_API_KEY")" || {
  echo "Cannot list models at $BASE_URL with this key (no network, wrong URL, or invalid key)."; exit 1; }
printf '%s' "$MODELS_JSON" | "$PY" -c 'import json,sys; ids=[m["id"] for m in json.load(sys.stdin)["data"]]; print("available:", ", ".join(ids)); sys.exit(0 if sys.argv[1] in ids else "model {} not available; rerun with MODEL=<one of the above>".format(sys.argv[1]))' "$MODEL"

# Formal-profile LLM limits: 15 s per call, 768 tokens, no retries.
export TPC_LLM_BASE_URL="$BASE_URL" TPC_LLM_MODEL="$MODEL" TPC_LLM_API_KEY="$DEEPSEEK_API_KEY"
export TPC_LLM_TIMEOUT=15 TPC_LLM_MAX_RETRIES=0 TPC_LLM_MAX_TOKENS=768
# Baseline agents use the repo's OpenAI-compatible runtime (DEEPSEEK_API_KEY, base URL below).
export CHINATRAVEL_OPENAI_BASE_URL="$BASE_URL"
# macOS: the harness forks one child per query; this avoids Objective-C fork crashes.
export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES

echo "== running: $CONFIGS | baselines: ${BASELINES:-none} | queries: $TAG"
mkdir -p "ablations/results_$TAG" "ablations/logs_$TAG"
METHODS=""
for cfg in $CONFIGS; do
  method="${cfg}_$TAG"
  METHODS="$METHODS $method"
  extra=()
  envs=()
  case "$cfg" in
    full)           ;;
    no_auditor)     envs=(TPC_V2_ENABLE_LLM_PARSER_AUDIT=0) ;;
    no_llm)         extra=(--no-llm) ;;
    no_repair_loop) envs=(TPC_V2_MAX_ROUNDS=0) ;;
    no_quality)     envs=(TPC_V2_ENABLE_QUALITY_ENRICHMENT=0) ;;
    *) echo "unknown config $cfg"; exit 1 ;;
  esac
  env ${envs[@]+"${envs[@]}"} "$PY" ablations/harness_launch.py \
    --method "$method" --query-dir "$QDIR" --results-root "ablations/results_$TAG" \
    ${extra[@]+"${extra[@]}"} > "ablations/logs_$TAG/$cfg.log" 2>&1 &
  echo "  started $cfg (log: $WT/ablations/logs_$TAG/$cfg.log)"
done
for agent in $BASELINES; do
  method="${agent}_$TAG"
  METHODS="$METHODS $method"
  "$PY" ablations/run_baseline.py --agent "$agent" --llm "deepseek/$MODEL" \
    --query-dir "$QDIR" --results-root "ablations/results_$TAG" \
    --logs-root agent_env/phase2_logs --method "$method" --timeout "$BASELINE_TIMEOUT" \
    > "ablations/logs_$TAG/baseline_$agent.log" 2>&1 &
  echo "  started baseline $agent (log: $WT/ablations/logs_$TAG/baseline_$agent.log)"
done
wait
tail -n 1 "ablations/logs_$TAG"/*.log

echo "== 6/6 scoring"
"$PY" ablations/score_ablation.py --queries "$QDIR" --results-root "ablations/results_$TAG" \
  --logs-root agent_env/phase2_logs --methods $METHODS --out "ablations/summary_phase2_$TAG" 2>/dev/null
if [ "$(cd "$KIT" && pwd -P)" != "$(cd ablations && pwd -P)" ]; then
  cp "ablations/summary_phase2_$TAG.md" "ablations/summary_phase2_$TAG.json" "ablations/summary_phase2_${TAG}_per_query.csv" "$KIT/"
fi
echo "Saved: $KIT/summary_phase2_$TAG.md (per query: summary_phase2_${TAG}_per_query.csv)"
