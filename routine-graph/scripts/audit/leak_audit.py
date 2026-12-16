"""Audit completed ablation runs for future information reaching the agent.

Three independent checks per answered question:
  1. snapshot bound  - the snapshot used must not contain any day after the question's day
  2. activity leak   - every retrieved activity must have started strictly before query_time
  3. profile leak    - every retrieved habit/routine must have >= 2 distinct visible days before query_time
"""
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


class Snap:
    """Read-only view of one snapshot database."""

    def __init__(self, path):
        self.c = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        self.act = {r[0]: (r[1], r[2], r[3]) for r in
                    self.c.execute("select event_id, participant, day, start_time from events")}
        self.days_present = sorted({int(d.removeprefix("DAY")) for _, d, _ in self.act.values()})
        self.seq = {r[0]: json.loads(r[1]) for r in self.c.execute("select sequence_id, event_ids from sequences")}
        self.habit = {r[0]: json.loads(r[1]) for r in self.c.execute("select habit_id, event_ids from habits")}
        self.routine = {r[0]: json.loads(r[1]) for r in self.c.execute("select routine_id, sequence_ids from routines")}


snaps, failures = {}, Counter()
checked = Counter()
examples = []

for run_dir in sorted(p for p in ROOT.iterdir() if p.is_dir()):
    answers = run_dir / "answers.jsonl"
    if not answers.is_file():
        continue
    records = [json.loads(line) for line in answers.read_text(encoding="utf-8").splitlines() if line.strip()]
    for rec in records:
        label = rec.get("snapshot")
        db = Path("data/snapshots") / f"{label}.db"
        if label not in snaps:
            snaps[label] = Snap(db)
        snap = snaps[label]
        cutoff = moment(*[p.strip() for p in rec["query_time"].split(",")])
        qday = cutoff[0]
        checked["questions"] += 1

        # 1. snapshot must not contain a day later than the question's day
        if snap.days_present and max(snap.days_present) > qday:
            failures["snapshot_contains_future_day"] += 1
            examples.append((run_dir.name, rec["example_id"], "snapshot",
                             f"{label} holds day {max(snap.days_present)} > query day {qday}"))

        visible = {eid for eid, (_, d, st) in snap.act.items() if moment(d, st) < cutoff}

        for ref in rec.get("retrieved_node_ids", []):
            channel, _, raw = str(ref).partition(":")
            if not raw.isdigit():
                continue
            nid = int(raw)
            checked[f"ref_{channel}"] += 1
            if channel == "activity":
                if nid not in snap.act:
                    failures["activity_missing_from_snapshot"] += 1
                elif nid not in visible:
                    failures["activity_after_cutoff"] += 1
                    _, d, st = snap.act[nid]
                    examples.append((run_dir.name, rec["example_id"], "activity",
                                     f"activity:{nid} starts {d} {st} >= cutoff {rec['query_time']}"))
            elif channel in ("habit", "routine"):
                if channel == "habit":
                    members = [e for e in snap.habit.get(nid, []) if e in visible]
                else:
                    members = [s for s in snap.routine.get(nid, [])
                               if all(e in visible for e in snap.seq.get(s, [None]))]
                    members = [snap.seq[s][0] for s in members]
                days = {snap.act[e][1] for e in members if e in snap.act}
                if len(days) < 2:
                    failures["profile_under_two_visible_days"] += 1
                    examples.append((run_dir.name, rec["example_id"], channel,
                                     f"{channel}:{nid} had {len(days)} visible day(s) at cutoff"))

print("runs audited:", [p.name for p in sorted(ROOT.iterdir()) if (p / 'answers.jsonl').is_file()])
print("snapshots touched:", {k: v.days_present for k, v in sorted(snaps.items())})
print()
print("checked:", dict(checked))
print()
if failures:
    print("FAILURES:", dict(failures))
    for row in examples[:15]:
        print("  ", row)
else:
    print("NO LEAKS: every retrieved activity started before its question's query_time,")
    print("          every retrieved profile had >= 2 distinct visible days at the cutoff,")
    print("          and no snapshot contained a day later than its question's day.")
