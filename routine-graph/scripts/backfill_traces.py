"""Backfill MLflow traces from each run's answers.jsonl, so the Traces tab shows per-question work.

The ablation runs were executed before MLflow Tracing was enabled, so the `spans` table is empty
and the UI's Traces tab is blank for all 25 runs. Everything a trace needs is nevertheless in
answers.jsonl: the ordered tool calls with their arguments and returned node ids, the evidence the
agent kept, the final text, the token counts and the per-question latency. This rebuilds one trace
per question from that record and attaches it to the run it came from.

What is real and what is not:

  * real -- the question, the ordered tool calls, each call's arguments and returned node ids, the
    predicted letter, the final response text, token counts, and the per-question latency, which
    becomes the root span's duration.
  * synthetic -- the placement of traces on the clock, because only the run's start time and each
    question's duration were recorded, not when each question began. Traces are spread evenly
    across the run's real wall-clock window.
  * not recorded at all -- per-tool-call timing and the model's turn boundaries. Tool spans are
    therefore given a nominal 1 ms each. That is not a measurement, but it is not far wrong either:
    a FAISS query plus a SQLite read is milliseconds, and the rest of a question's 24 s is model
    time. Every span carries a `timing` attribute saying which of these applies, and each trace is
    tagged `timing=partly_synthetic` so nobody mistakes the Gantt view for measured latency.

Writes go through the running tracking server rather than straight to the SQLite file, so they do
not contend with the server's own connection.

    MLFLOW_TRACKING_URI=http://127.0.0.1:5000 \
    uv run --no-sync python scripts/backfill_traces.py --run full_steps15_rep1
    MLFLOW_TRACKING_URI=http://127.0.0.1:5000 \
    uv run --no-sync python scripts/backfill_traces.py --all
"""
import argparse
import json
import os
import time
from pathlib import Path

RUNS = Path("data/egomemreason/ablation_snap")
ANNOTATIONS = Path("data/egomemreason/annotations_public.jsonl")
EXPERIMENT = "egomemreason_ablation"
MS = 1_000_000  # nanoseconds per millisecond

NOTE = ("per-call timing was not recorded; this span is a nominal 1 ms placeholder and its "
        "position shows order only")


def load_questions() -> dict:
    """Question text and options, keyed by p_id, for the root span's inputs."""
    questions = {}
    for line in ANNOTATIONS.open(encoding="utf-8"):
        item = json.loads(line)
        key = item.get("p_id") or item.get("id")
        questions[key] = {"question": item.get("question"), "options": item.get("options")}
    return questions


def backfill(client, experiment_id, run_id, run_name, directory, questions, replace):
    records = [json.loads(line) for line in (directory / "answers.jsonl").open(encoding="utf-8")]
    summary = json.loads((directory / "run_summary.json").read_text(encoding="utf-8"))
    config, metrics = summary["configuration"], summary["metrics"]

    def traced() -> list:
        """Trace ids already present for this run, paged out in full so --replace is complete."""
        found, token = [], None
        while True:
            page = client.search_traces(locations=[experiment_id], max_results=500,
                                        filter_string=f"tags.run_name = '{run_name}'",
                                        page_token=token)
            found += [trace.info.trace_id for trace in page]
            token = getattr(page, "token", None)
            if not token:
                return found

    existing = traced()
    if existing and not replace:
        return 0, f"{len(existing)} traces already present; pass --replace to rebuild"
    if existing:
        # Delete by id so a half-finished backfill can simply be redone without touching
        # traces that belong to other runs in the same experiment.
        for start in range(0, len(existing), 100):
            client.delete_traces(experiment_id=experiment_id,
                                 trace_ids=existing[start:start + 100])

    # The run's real window. Each question's duration is real; only its placement is spread.
    run = client.get_run(run_id)
    base_ns = run.info.start_time * MS
    span_ns = max(int(metrics["wall_seconds"] * 1e9), 1) // max(len(records), 1)

    written = 0
    for index, record in enumerate(records):
        started = base_ns + index * span_ns
        duration = max(int(record["seconds"] * 1e9), MS)
        asked = questions.get(record["p_id"], {})
        trace = client.start_trace(
            name=f"{record['query_type']} | {record['p_id']}",
            span_type="AGENT",
            experiment_id=experiment_id,
            run_id=run_id,
            start_time_ns=started,
            inputs={"question": asked.get("question"), "options": asked.get("options"),
                    "participant": record["identity"], "query_time": record["query_time"],
                    "snapshot": record["snapshot"]},
            attributes={"ablation": record["ablation"], "chat_model": record["chat_model"],
                        "max_steps": config["max_steps"], "replicate": config["repeat"],
                        "channels": " ".join(config["channels"]),
                        "tool_calls": record["tool_call_count"],
                        "retrieved_nodes": len(record.get("retrieved_node_ids") or []),
                        "limit_reached": record["limit_reached"],
                        "forced_answer": record["forced_answer"],
                        "tokens": record.get("tokens"),
                        "latency_seconds": record["seconds"],
                        "timing": "duration is the recorded per-question latency; start time is "
                                  "spread evenly across the run's wall-clock window"},
            tags={"run_name": run_name, "query_type": record["query_type"],
                  "ablation": record["ablation"], "p_id": record["p_id"],
                  "max_steps": str(config["max_steps"]),
                  "limit_reached": str(record["limit_reached"]),
                  "timing": "partly_synthetic"})

        cursor = started
        for call in record["tool_calls"]:
            child = client.start_span(name=call["tool"], trace_id=trace.trace_id,
                                      parent_id=trace.span_id, span_type="RETRIEVER",
                                      inputs=call["arguments"], start_time_ns=cursor,
                                      attributes={"call_index": call["step"], "timing": NOTE})
            client.end_span(trace_id=trace.trace_id, span_id=child.span_id,
                            outputs={"returned": call["returned"]}, end_time_ns=cursor + MS)
            cursor += MS

        if record["forced_answer"]:
            # The graph never produced an answer message; the eval made one extra call from notes.
            forced = client.start_span(name="forced_answer", trace_id=trace.trace_id,
                                       parent_id=trace.span_id, span_type="LLM",
                                       inputs={"evidence": record.get("evidence")},
                                       start_time_ns=started + duration - MS,
                                       attributes={"reason": "step budget exhausted before the "
                                                             "agent emitted an answer message",
                                                   "timing": NOTE})
            client.end_span(trace_id=trace.trace_id, span_id=forced.span_id,
                            outputs={"predicted_answer": record["predicted_answer"]},
                            end_time_ns=started + duration)

        client.end_trace(trace_id=trace.trace_id,
                         outputs={"predicted_answer": record["predicted_answer"],
                                  "response": record["raw_response"]},
                         end_time_ns=started + duration,
                         status="ERROR" if record["limit_reached"] else "OK")
        written += 1
    return written, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="append", default=[], help="run name; repeatable")
    parser.add_argument("--all", action="store_true", help="every run in the matrix")
    parser.add_argument("--replace", action="store_true", help="delete existing traces first")
    args = parser.parse_args()
    if not args.run and not args.all:
        parser.error("pass --run <name> (repeatable) or --all")

    from mlflow import MlflowClient
    client = MlflowClient()
    print(f"tracking URI: {os.environ.get('MLFLOW_TRACKING_URI', '(default)')}")
    experiment = client.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        raise SystemExit(f"experiment {EXPERIMENT!r} not found")

    wanted = None if args.all else set(args.run)
    runs = {run.info.run_name: run.info.run_id
            for run in client.search_runs([experiment.experiment_id], max_results=200)}
    targets = [name for name in sorted(runs) if wanted is None or name in wanted]
    missing = sorted((wanted or set()) - set(runs))
    if missing:
        raise SystemExit(f"no MLflow run named: {', '.join(missing)}")

    total = 0
    for name in targets:
        directory = RUNS / name
        if not (directory / "answers.jsonl").is_file():
            print(f"  {name:<26} skipped, no answers.jsonl")
            continue
        started = time.monotonic()
        written, note = backfill(client, experiment.experiment_id, runs[name], name,
                                 directory, load_questions(), args.replace)
        total += written
        elapsed = time.monotonic() - started
        if note:
            print(f"  {name:<26} {note}")
        else:
            print(f"  {name:<26} {written} traces in {elapsed:.0f}s")
    print(f"\n{total} traces written to experiment {experiment.experiment_id} ({EXPERIMENT})")


if __name__ == "__main__":
    raise SystemExit(main())
