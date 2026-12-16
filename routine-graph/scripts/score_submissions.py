"""Score every run's submission.json against the EgoMemReason held-out answer key.

The leaderboard Space exposes a /score_only endpoint that validates a submission and returns
per-category accuracy immediately. It persists nothing and posts nothing publicly: getting a row
on the public leaderboard is a separate, manual email to the maintainer. This script therefore
only measures; it does not publish.

The score depends on the option-letter mapping, which the benchmark reshuffled in v1.1, so the
local annotations file must match the published one. Verified by digest before any scoring.

    uv run --no-project --with gradio_client python scripts/score_submissions.py
"""
import argparse
import csv
import hashlib
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

SPACE = "Ted412/EgoMemReason"
ANNOTATIONS_URL = "https://huggingface.co/datasets/Ted412/EgoMemReason/resolve/main/annotations_public.jsonl"
RUNS = Path("data/egomemreason/ablation_snap")
LOCAL_ANNOTATIONS = Path("data/egomemreason/annotations_public.jsonl")
OUT = Path("reports/scores")

# Order matches the leaderboard's own column order.
CATEGORIES = ["Cumulative State Tracking", "Temporal Counting", "Event Ordering",
              "Event Linking", "Spatial Preference", "Activity Pattern"]
ROW = re.compile(r"^\|\s*([^|]+?)\s*\|\s*\*\*([\d.]+)\*\*\s*\|$", re.M)


def digest(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def check_annotations() -> str:
    """A stale local annotations file scores near the random baseline, silently."""
    local = digest(LOCAL_ANNOTATIONS)
    request = urllib.request.Request(ANNOTATIONS_URL, headers={"User-Agent": "research-client/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        remote = hashlib.md5(response.read()).hexdigest()
    if local != remote:
        raise SystemExit(f"Local annotations ({local}) differ from the published file ({remote}). "
                         "Option letters may have been reshuffled; re-run the eval before scoring.")
    return local


def parse(markdown: str) -> dict:
    scores = {name: float(value) for name, value in ROW.findall(markdown)}
    missing = [c for c in CATEGORIES + ["Overall"] if c not in scores]
    if missing:
        raise ValueError(f"response missing {missing}: {markdown[:200]}")
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pause", type=float, default=3.0, help="seconds between submissions")
    parser.add_argument("--skip-annotation-check", action="store_true")
    parser.add_argument("--run", action="append", default=None, metavar="NAME",
                        help="score only this run directory under data/egomemreason/ablation_snap (repeatable); "
                             "the endpoint allows 5 scorings per day")
    args = parser.parse_args()
    # A partial scoring must not overwrite the results of record.
    out = OUT / "demo" if args.run else OUT

    from gradio_client import Client, handle_file

    sha = "unchecked"
    if not args.skip_annotation_check:
        sha = check_annotations()
        print(f"annotations match the published v1.1 file (md5 {sha})")

    runs = []
    for directory in sorted(p for p in RUNS.iterdir() if p.is_dir()):
        submission = directory / "submission.json"
        summary = directory / "run_summary.json"
        if args.run and directory.name not in args.run:
            continue
        if submission.is_file() and summary.is_file():
            runs.append((directory, json.loads(summary.read_text(encoding="utf-8"))))
    print(f"scoring {len(runs)} submissions against {SPACE}")

    out.mkdir(parents=True, exist_ok=True)
    (out / "raw").mkdir(exist_ok=True)
    client = Client(SPACE, verbose=False)

    rows, failures = [], []
    for index, (directory, summary) in enumerate(runs, 1):
        name = directory.name
        config = summary["configuration"]
        metrics = summary["metrics"]
        try:
            reply = client.predict(file=handle_file(str(directory / "submission.json")),
                                   api_name="/score_only")
            scores = parse(reply)
        except Exception as error:
            failures.append((name, f"{type(error).__name__}: {error}"))
            print(f"  [{index:2d}/{len(runs)}] {name:<26} FAILED {type(error).__name__}")
            continue
        (out / "raw" / f"{name}.md").write_text(reply, encoding="utf-8")
        row = {"run": name, "config": config["ablation"], "max_steps": config["max_steps"],
               "replicate": config["repeat"], "channels": " ".join(config["channels"]),
               "follow_edges": config["follow_edges"], "overall": scores["Overall"]}
        row.update({category: scores[category] for category in CATEGORIES})
        # Carry the cost/behaviour columns so accuracy can be read against them in one file.
        row.update({"answered": metrics["answered"], "limit_reached": metrics["limit_reached"],
                    "forced_answers": metrics["forced_answers"],
                    "unparsed_fallbacks": metrics["unparsed_fallbacks"],
                    "tool_calls_mean": metrics["tool_calls_mean"],
                    "retrieved_nodes_mean": metrics["retrieved_nodes_mean"],
                    "total_tokens": metrics["total_tokens"],
                    "latency_median_s": metrics["latency_median_s"]})
        rows.append(row)
        print(f"  [{index:2d}/{len(runs)}] {name:<26} overall {scores['Overall']:5.1f}%")
        if index < len(runs):
            time.sleep(args.pause)

    if not rows:
        raise SystemExit("no submissions scored")

    wide = out / "egomemreason_scores.csv"
    fields = (["run", "config", "max_steps", "replicate", "channels", "follow_edges", "overall"]
              + CATEGORIES
              + ["answered", "limit_reached", "forced_answers", "unparsed_fallbacks",
                 "tool_calls_mean", "retrieved_nodes_mean", "total_tokens", "latency_median_s"])
    with wide.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["config"], r["max_steps"], r["replicate"])))

    # Long form, one score per line: easier to pivot or plot than the wide table.
    long = out / "egomemreason_scores_long.csv"
    with long.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "config", "max_steps", "replicate", "category", "score"])
        for row in sorted(rows, key=lambda r: (r["config"], r["max_steps"], r["replicate"])):
            for category in CATEGORIES + ["overall"]:
                key = category if category != "overall" else "overall"
                writer.writerow([row["run"], row["config"], row["max_steps"], row["replicate"],
                                 "Overall" if category == "overall" else category, row[key]])

    # config x step-limit matrix of overall accuracy, averaged over replicates.
    matrix = out / "egomemreason_overall_matrix.csv"
    configs = sorted({r["config"] for r in rows})
    limits = sorted({r["max_steps"] for r in rows})
    with matrix.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["config"] + [f"steps_{limit}" for limit in limits])
        for config in configs:
            line = [config]
            for limit in limits:
                cell = [r["overall"] for r in rows
                        if r["config"] == config and r["max_steps"] == limit]
                line.append(round(sum(cell) / len(cell), 2) if cell else "")
            writer.writerow(line)

    meta = out / "scoring_run.json"
    meta.write_text(json.dumps({
        "scored_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "space": SPACE, "endpoint": "/score_only", "runs_scored": len(rows),
        "annotations_md5": sha, "published": False,
        "note": "Scores obtained from the Space's private scoring endpoint. Nothing was persisted "
                "there and no leaderboard row was created; public listing requires emailing the "
                "maintainer separately.",
        "failures": failures}, indent=2), encoding="utf-8")

    print(f"\nwrote {wide}\n      {long}\n      {matrix}\n      {meta}")
    if failures:
        print(f"\n{len(failures)} submissions failed:", file=sys.stderr)
        for name, error in failures:
            print(f"  {name}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
