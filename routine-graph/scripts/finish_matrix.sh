#!/usr/bin/env bash
# Finish the ablation matrix in one process: full at limit 10, then limit 15, then limit 5.
#
# This replaces queue_step_sweeps.sh, which waited for a run_summary.json to appear and so
# could not tell "still running" from "died twelve hours ago". It polled a success file with no
# liveness check, and sat idle all night after a transient API outage killed the run it waited on.
# Running the remaining sweeps in sequence in a single process removes the sentinel entirely.
#
# No set -e: a sweep that exhausts its relaunches must not stop the sweeps after it.
set -uo pipefail
cd "$(dirname "$0")/.."

echo "=== $(date '+%F %T')  finishing matrix: full at 10, then sweep 15, then sweep 5"

# Arguments are <max-steps> [replicate] [ablation ...].
bash scripts/run_ablation_matrix.sh 10 1 full
bash scripts/run_ablation_matrix.sh 15 1
bash scripts/run_ablation_matrix.sh 5 1

echo "=== $(date '+%F %T')  all remaining runs attempted; status:"
python - <<'PY'
import json
from pathlib import Path
root = Path("data/egomemreason/ablation_snap")
rows = []
for d in sorted(p for p in root.iterdir() if p.is_dir()):
    summary = d / "run_summary.json"
    if summary.is_file():
        config = json.loads(summary.read_text(encoding="utf-8")).get("configuration", {})
        rows.append((d.name, "complete", config.get("max_steps")))
    else:
        answers = d / "answers.jsonl"
        n = sum(1 for _ in answers.open(encoding="utf-8")) if answers.is_file() else 0
        rows.append((d.name, f"INCOMPLETE {n}/500", "?"))
width = max(len(r[0]) for r in rows)
for name, state, steps in rows:
    print(f"{name:<{width}}  steps={steps:<4} {state}")
print(f"{sum(1 for r in rows if r[1] == 'complete')}/{len(rows)} directories complete")
PY
