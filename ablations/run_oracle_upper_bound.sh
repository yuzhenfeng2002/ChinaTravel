#!/usr/bin/env bash
# Upper-bound experiment: LLM4OR4TPC with perfect understanding of the request.
#
# The planner gets the official ground-truth constraints (hard_logic_py) and judges
# every candidate with the official evaluator. NOT a valid competition setting: it
# measures how far search and repair can go if understanding were perfect.
# Same 100 Phase 2 queries, model, thinking switch and limits as run_ablation.sh;
# DP/MILP stay off. Results are scored next to full_all / no_llm_all if present.
#
# Run from zsh in your Python environment (e.g. conda activate chinatravel):
#   export DEEPSEEK_API_KEY='<your key>'
#   bash ~/Documents/GitHub/ChinaTravel-merged/ablations/run_oracle_upper_bound.sh
#
# Optional: CONFIGS="oracle_full oracle_no_llm" (default both)  N_QUERIES=20  MODEL=deepseek-flash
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
N_QUERIES="${N_QUERIES:-0}"
MODEL="${MODEL:-deepseek-flash}"
export DEEPSEEK_THINKING="${DEEPSEEK_THINKING-disabled}"
BASE_URL="${BASE_URL:-https://api.deepseek.com}"
CONFIGS="${CONFIGS:-oracle_full oracle_no_llm}"
BASELINES=""
if [ "$N_QUERIES" = "0" ]; then TAG="all"; else TAG="n$N_QUERIES"; fi
QDIR="ablations/queries_$TAG"
case " $CONFIGS " in *" oracle_full "*)
  : "${DEEPSEEK_API_KEY:?Set DEEPSEEK_API_KEY first (needed for oracle_full): export DEEPSEEK_API_KEY='<your key>'}" ;;
esac

echo "== 1/5 merged code: $WT"
if [ -f "$WT/$MARKER" ]; then
  echo "Plain folder (no git), merged code version: $(head -n 1 "$WT/$MARKER")"
else
  if ! git -C "$REPO" rev-parse --git-dir >/dev/null 2>&1; then
    echo "ERROR: $REPO has neither the merged code package ($MARKER) nor a .git folder,"
    echo "so the merged code cannot be found. Either unzip ChinaTravel-merged.zip and run"
    echo "  bash <that folder>/ablations/run_oracle_upper_bound.sh"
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
  cp "$KIT/score_ablation.py" "$KIT/export_phase2_queries.py" "$KIT/oracle_launch.py" ablations/
fi

echo "== 2/5 python environment"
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

echo "== 3/5 sandbox and queries"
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

if [ ! -d "$QDIR" ] || [ -z "$(ls -A "$QDIR" 2>/dev/null)" ]; then
  "$PY" ablations/export_phase2_queries.py --n "$N_QUERIES" --seed 0 --out "$QDIR"
fi
echo "queries: $(ls "$QDIR" | wc -l | tr -d ' ') in $QDIR"

echo "== 4/5 running: $CONFIGS (model: $MODEL, thinking: ${DEEPSEEK_THINKING:-model default})"
case " $CONFIGS " in *" oracle_full "*)
  MODELS_JSON="$(curl -fsS "$BASE_URL/models" -H "Authorization: Bearer $DEEPSEEK_API_KEY")" || {
    echo "Cannot list models at $BASE_URL with this key (no network, wrong URL, or invalid key)."; exit 1; }
  printf '%s' "$MODELS_JSON" | "$PY" -c 'import json,sys; ids=[m["id"] for m in json.load(sys.stdin)["data"]]; print("available:", ", ".join(ids)); sys.exit(0 if sys.argv[1] in ids else "model {} not available; rerun with MODEL=<one of the above>".format(sys.argv[1]))' "$MODEL"
;; esac
export TPC_LLM_BASE_URL="$BASE_URL" TPC_LLM_MODEL="$MODEL" TPC_LLM_API_KEY="${DEEPSEEK_API_KEY:-EMPTY}"
export TPC_LLM_TIMEOUT=15 TPC_LLM_MAX_RETRIES=0 TPC_LLM_MAX_TOKENS=768
export OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES
mkdir -p "ablations/results_$TAG" "ablations/logs_$TAG"
for cfg in $CONFIGS; do
  case "$cfg" in
    oracle_full)   extra=() ;;
    oracle_no_llm) extra=(--no-llm) ;;
    *) echo "unknown config $cfg (use oracle_full / oracle_no_llm)"; exit 1 ;;
  esac
  "$PY" ablations/oracle_launch.py --method "${cfg}_$TAG" --query-dir "$QDIR" \
    --results-root "ablations/results_$TAG" ${extra[@]+"${extra[@]}"} > "ablations/logs_$TAG/$cfg.log" 2>&1 &
  echo "  started $cfg (log: $WT/ablations/logs_$TAG/$cfg.log)"
done
wait
tail -n 1 "ablations/logs_$TAG"/oracle_*.log

echo "== 5/5 scoring (with the earlier runs for comparison, if present)"
METHODS=""
for m in full_$TAG no_llm_$TAG; do [ -d "ablations/results_$TAG/$m" ] && METHODS="$METHODS $m"; done
for cfg in $CONFIGS; do METHODS="$METHODS ${cfg}_$TAG"; done
"$PY" ablations/score_ablation.py --queries "$QDIR" --results-root "ablations/results_$TAG" \
  --logs-root agent_env/phase2_logs --methods $METHODS --out "ablations/summary_oracle_$TAG" 2>/dev/null
if [ "$(cd "$KIT" && pwd -P)" != "$(cd ablations && pwd -P)" ]; then
  cp "ablations/summary_oracle_$TAG".* "ablations/summary_oracle_${TAG}"_*.csv "ablations/summary_oracle_${TAG}_by_type.md" "$KIT/" 2>/dev/null || true
fi
echo "Saved: $WT/ablations/summary_oracle_$TAG.md (+ _per_query.csv, _per_constraint.csv, _by_type.md)"
