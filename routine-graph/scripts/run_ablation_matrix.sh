#!/usr/bin/env bash
# Run one sweep of the EgoMemReason ablation matrix: every ablation once, at one agent step limit.
#
# The step limit is the sweep's identity, and it is in every name this script produces:
#
#     data/egomemreason/ablation_snap/<ablation>_steps<NN>_rep<N>/
#
# so full_steps10_rep1 is the full configuration at --max-steps 10, first replicate. An earlier
# version of this script indexed sweeps by a repeat number that only sometimes equalled the step
# limit (run1 and run2 = 20, run4 = 10, run15 = 15, run5 = 5), which made the directories
# unreadable without a lookup table. Old directories were renamed; runs.json records the mapping.
#
# Sweeps rather than loose runs, so an interrupted matrix still has complete ablation coverage.
# Each run owns its output directory and resumes from its own answers.jsonl, so re-running the
# same sweep after a failure continues where it stopped instead of re-paying for answered questions.
#
# max_steps is LangGraph's recursion_limit and counts supersteps, not tool calls. The earlier
# "about two supersteps per tool call" note was wrong: measured tool_calls_mean barely moved
# between limit 20 and limit 10 while 117/500 questions hit the limit, so the agent issues several
# tool calls per superstep.
#
# A directory must never mix step limits: the eval resumes from answers.jsonl and skips questions
# already answered, which would silently leave earlier answers at the old limit. Because the limit
# is part of the directory name, a different limit cannot land in an existing directory by accident.
#
# Each ablation is relaunched on a non-zero exit, because the eval resumes from answers.jsonl and a
# transient API outage once killed a run at question 237 of 500. A run is finished only when it has
# written run_summary.json; that file, not the exit status, is the completion signal.
#
#     scripts/run_ablation_matrix.sh 20              # limit 20, replicate 1, all five ablations
#     scripts/run_ablation_matrix.sh 20 2            # limit 20, replicate 2 (the noise-floor pair)
#     scripts/run_ablation_matrix.sh 10 1 habit full # limit 10, replicate 1, only these ablations
set -euo pipefail

STEPS="${1:?usage: run_ablation_matrix.sh <max-steps> [replicate] [ablation ...]}"
shift
case "$STEPS" in
    ''|*[!0-9]*) echo "max-steps must be a number, got '$STEPS'" >&2; exit 2 ;;
esac

REP=1
if [ "$#" -gt 0 ] && [ -z "${1//[0-9]/}" ]; then
    REP="$1"
    shift
fi

ABLATIONS=("$@")
[ "${#ABLATIONS[@]}" -eq 0 ] && ABLATIONS=(activity next habit routine full)

cd "$(dirname "$0")/.."
# The eval reads OPENAI_* ; the key lives only in the gitignored .env as QWEN_*.
set -a; . ./.env; set +a
export OPENAI_API_KEY="$QWEN_API_KEY" OPENAI_BASE_URL="$QWEN_BASE_URL"
export PYTHONPATH=src

MODEL="${ABLATION_MODEL:-qwen4-max}"
ROOT="data/egomemreason/ablation_snap"
ATTEMPTS="${ATTEMPTS:-4}"
SLUG="steps$(printf '%02d' "$STEPS")_rep${REP}"
mkdir -p "$ROOT"

echo "sweep $SLUG: --max-steps $STEPS, replicate $REP, ablations: ${ABLATIONS[*]}"

failed=()
for ablation in "${ABLATIONS[@]}"; do
    name="${ablation}_${SLUG}"
    out="$ROOT/$name"
    if [ -f "$out/run_summary.json" ]; then
        echo "=== $(date '+%F %T')  $name already complete, skipping"
        continue
    fi
    echo "=== $(date '+%F %T')  $name  steps=$STEPS -> $out"
    for attempt in $(seq 1 "$ATTEMPTS"); do
        if [ "$attempt" -gt 1 ]; then
            echo "--- $(date '+%F %T')  relaunch $attempt/$ATTEMPTS for $name, resuming from answers.jsonl"
            sleep 60
        fi
        status=0
        uv run --with langchain-openai python -m routine_graph.eval_egomemreason \
            data/egomemreason/annotations_public.jsonl \
            --snapshot-dir data/snapshots \
            --output "$out" \
            --chat-provider openai --chat-model "$MODEL" \
            --ablation "$ablation" --repeat "$REP" \
            --max-steps "$STEPS" \
            --workers 6 --experiment egomemreason_ablation \
            --run-name "$name" || status=$?
        [ "$status" -eq 0 ] && break
        echo "!!! $(date '+%F %T')  $name exited $status on attempt $attempt"
    done
    if [ -f "$out/run_summary.json" ]; then
        # One readable index of the matrix, rebuilt from the runs themselves.
        python - "$ROOT" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
index = {}
for summary in sorted(root.glob("*/run_summary.json")):
    config = json.loads(summary.read_text(encoding="utf-8")).get("configuration", {})
    index[summary.parent.name] = {"config": config.get("ablation"),
                                  "max_steps": config.get("max_steps"),
                                  "replicate": config.get("repeat")}
(root / "runs.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
PY
    else
        echo "!!! $(date '+%F %T')  giving up on $name after $ATTEMPTS attempts" >&2
        failed+=("$name")
    fi
done

if [ "${#failed[@]}" -gt 0 ]; then
    echo "=== $(date '+%F %T')  sweep $SLUG incomplete: ${failed[*]}" >&2
    exit 1
fi
echo "=== $(date '+%F %T')  sweep $SLUG complete"
