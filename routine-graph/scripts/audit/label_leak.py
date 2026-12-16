"""bounded() recomputes a profile's observation_count/day_count from visible members only, but the
profile's label and description text were summarised from the FULL cluster at build time - which can
include member activities occurring later on the question's own day. Quantify that exposure."""
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(sys.argv[1])


def clock_seconds(clock):
    parts = [int(p) for p in clock.split(":")]
    while len(parts) < 3:
        parts.append(0)
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def moment(day, clock):
    return int(day.removeprefix("DAY")), clock_seconds(clock)


snaps = {}


def snap(label):
    if label not in snaps:
        c = sqlite3.connect(f"file:data/snapshots/{label}.db?mode=ro", uri=True)
        snaps[label] = {
            "act": {r[0]: (r[1], r[2]) for r in c.execute("select event_id, day, start_time from events")},
            "seq": {r[0]: json.loads(r[1]) for r in c.execute("select sequence_id, event_ids from sequences")},
            "habit": {r[0]: json.loads(r[1]) for r in c.execute("select habit_id, event_ids from habits")},
            "routine": {r[0]: json.loads(r[1]) for r in c.execute("select routine_id, sequence_ids from routines")},
        }
    return snaps[label]


stats = Counter()
for run_dir in sorted(p for p in ROOT.iterdir() if (p / "answers.jsonl").is_file()):
    for line in (run_dir / "answers.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        s = snap(rec["snapshot"])
        cutoff = moment(*[p.strip() for p in rec["query_time"].split(",")])
        for ref in rec.get("retrieved_node_ids", []):
            channel, _, raw = str(ref).partition(":")
            if channel not in ("habit", "routine") or not raw.isdigit():
                continue
            nid = int(raw)
            stats["profile refs shown"] += 1
            if channel == "habit":
                members = s["habit"].get(nid, [])
            else:
                members = [e for sid in s["routine"].get(nid, []) for e in s["seq"].get(sid, [])]
            after = [e for e in members if e in s["act"] and moment(*s["act"][e]) >= cutoff]
            if after:
                stats["profiles whose summary text drew on post-cutoff activities"] += 1
                stats["post-cutoff member activities involved"] += len(after)
                same_day = [e for e in after if moment(*s["act"][e])[0] == cutoff[0]]
                if same_day:
                    stats["  ...of which on the question's own day"] += 1

for k, v in sorted(stats.items(), key=lambda kv: -kv[1]):
    print(f"{v:>7}  {k}")
