"""DAY1 questions have no day1-1 snapshot (profiles need two days), so they fall back to day1-2,
whose database physically contains day 2. Check what the agent actually saw."""
import json
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(sys.argv[1])
c = sqlite3.connect("file:data/snapshots/day1-2.db?mode=ro", uri=True)
act = {r[0]: (r[1], r[2]) for r in c.execute("select event_id, day, start_time from events")}

stats = Counter()
offenders = []
for run_dir in sorted(p for p in ROOT.iterdir() if (p / "answers.jsonl").is_file()):
    for line in (run_dir / "answers.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if not rec["query_time"].strip().startswith("DAY1,"):
            continue
        stats[f"{run_dir.name}: DAY1 questions"] += 1
        refs = [str(r) for r in rec.get("retrieved_node_ids", [])]
        # any profile at all is a leak for DAY1: a profile needs two distinct visible days
        profiles = [r for r in refs if r.startswith(("habit:", "routine:"))]
        if profiles:
            stats[f"{run_dir.name}: DAY1 with profile refs"] += 1
            offenders.append((run_dir.name, rec["example_id"], profiles[:5]))
        # any retrieved activity from day 2
        day2 = [r for r in refs if r.startswith("activity:")
                and act.get(int(r.split(":")[1]), ("DAY?",))[0] == "DAY2"]
        if day2:
            stats[f"{run_dir.name}: DAY1 with DAY2 activity refs"] += 1
            offenders.append((run_dir.name, rec["example_id"], day2[:5]))
        # cluster_id exposure: habit membership computed using day 2 could leak via an activity's cluster_id
        blob = json.dumps(rec.get("retrieved_content", ""))
        if "cluster_id" in blob:
            stats[f"{run_dir.name}: DAY1 content mentions cluster_id"] += 1

for k, v in sorted(stats.items()):
    print(f"{v:>5}  {k}")
print()
print("offending records:", offenders[:10] if offenders else "none")
