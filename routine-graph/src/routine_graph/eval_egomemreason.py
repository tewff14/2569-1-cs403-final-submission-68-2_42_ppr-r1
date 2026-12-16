"""Answer EgoMemReason questions with the routine-graph agent, using only memory from before each question's time.

The graph is built from all 7 days, so the retriever here hides what happened after the question's query_time:
- activities are visible only if they started before the query time;
- a habit or routine is visible only if its activities before the query time span at least two days, and its
  observation/day counts are recomputed from those activities. Its stored label and description were summarised
  from all days, so profiles can still leak some later information (most questions are asked on DAY7 evenings,
  near the end of the recordings, where there is little to leak).

Writes one JSON line per answered question (resumable) and a leaderboard submission file:

    GOOGLE_API_KEY=... python -m routine_graph.eval_egomemreason annotations_public.jsonl --db data/egolife_all_linear.db \\
        --index data/egolife_all_linear.faiss --output data/egomemreason
"""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import random
import re
import statistics
import threading
import time

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.callbacks import get_usage_metadata_callback

from routine_graph.agent.query_agent import QueryAgent
from routine_graph.database.sqlite_controller import CHANNELS, Database
from routine_graph.models import clock_seconds
from routine_graph.retrieval import Retriever, compact_node
from routine_graph.tracking import ResourceMonitor, configure_mlflow, storage_sizes, token_totals
from routine_graph.utils.embedding import ActivityEmbedder

# Ablation rows: (searchable channels, whether the agent can walk next edges to earlier/later activities).
ABLATIONS = {
    "activity": (("activity",), False),                    # 1: activity search only
    "next": (("activity",), True),                         # 2: + next edges
    "habit": (("activity", "habit"), True),                # 3: + habit profiles
    "routine": (("activity", "routine"), True),            # 4: + routine profiles
    "full": (("activity", "habit", "routine"), True),      # 5: full system
}


SNAPSHOT_PATTERN = re.compile(r"^day1-(\d+)$")


def available_snapshots(snapshot_dir: str) -> dict[int, tuple[str, str]]:
    """Last day -> (db path, index path) for every day1-N snapshot built in this directory."""
    directory = Path(snapshot_dir)
    found = {}
    for db in sorted(directory.glob("day1-*.db")):
        match = SNAPSHOT_PATTERN.match(db.stem)
        if match:
            found[int(match[1])] = (str(db), str(db.with_suffix(".faiss")))
    if not found:
        raise ValueError(f"No day1-N.db snapshots in {snapshot_dir}; run routine_graph.build_snapshots first")
    return found


def snapshot_for(day: int, last_days) -> int:
    """The snapshot whose range does not extend past the question's day.

    DAY1 questions have no such snapshot, because a profile needs two distinct days; the smallest snapshot is used
    and TimeBoundedRetriever then hides every profile anyway, so nothing from a later day can leak.
    """
    usable = [last for last in last_days if last <= day]
    return max(usable) if usable else min(last_days)


def moment(day: str, clock: str) -> tuple[int, int]:
    return int(day.removeprefix("DAY")), clock_seconds(clock)


def parse_query_time(value: str) -> tuple[int, int]:
    day, clock = (part.strip() for part in value.split(","))
    return moment(day, clock)


class TimeBoundedRetriever(Retriever):
    """A Retriever that only shows one participant's memory up to a cutoff moment."""

    def __init__(self, db: Database, index_path: str, participant: str, cutoff: tuple[int, int], embedder=None, min_days: int = 2):
        super().__init__(db, index_path, embedder)
        self.participant, self.cutoff, self.min_days = participant, cutoff, min_days
        activities = db.records("activity", participant)
        self.visible = {a["event_id"] for a in activities if moment(a["day"], a["start_time"]) < cutoff}
        self.days = {a["event_id"]: a["day"] for a in activities}
        self.sequence_events = {s[0]: json.loads(s[5]) for s in db.get_sequences() if s[1] == participant}

    def bounded(self, channel: str, node: dict) -> dict | None:
        """The node as it looked at the cutoff, or None if it did not exist yet."""
        if channel == "activity":
            return node if node["event_id"] in self.visible else None
        if channel == "habit":
            members = [id_ for id_ in node["event_ids"] if id_ in self.visible]
            days = {self.days[id_] for id_ in members}
        else:
            members = [id_ for id_ in node["sequence_ids"] if all(e in self.visible for e in self.sequence_events.get(id_, [None]))]
            days = {self.days[self.sequence_events[id_][0]] for id_ in members}
        if len(days) < self.min_days:
            return None
        return {**node, "observation_count": len(members), "day_count": len(days),
                "event_ids" if channel == "habit" else "sequence_ids": members}

    def search(self, channel, query, *, participant=None, day=None, limit=5):
        self._validate(channel, limit)
        with self.lock:
            nodes = [bounded for node in self.db.records(channel, self.participant, day)
                     if (bounded := self.bounded(channel, node)) is not None]
            if not nodes:
                return []
            self._refresh()
            if self.embedder is None:
                self.embedder = ActivityEmbedder(**self.db.setting("embedding_configuration"))
            id_column = CHANNELS[channel][1]
            lookup = {node[id_column]: node for node in nodes}
            hits = self.indexes[channel].search(self.embedder.embed_query(query), limit, set(lookup))
            return [{"channel": channel, "id": id_, "score": score, "node": compact_node(lookup[id_])} for id_, score in hits]

    def inspect(self, channel, node_id, *, participant=None, limit=20, offset=0):
        node = self.db.get_node(channel, node_id)
        if node is None or node["participant"] != self.participant or self.bounded(channel, node) is None:
            return {"error": "Node not found for this participant"}
        result = super().inspect(channel, node_id, participant=self.participant, limit=limit, offset=offset)
        result["node"] = compact_node(self.bounded(channel, node))
        result["activities"] = [item for item in result.get("activities", []) if item["node"]["event_id"] in self.visible]
        return result

    def follow(self, event_id, *, participant=None, direction="after", limit=5):
        if event_id not in self.visible:
            return []
        result = []
        for node in super().follow(event_id, participant=self.participant, direction=direction, limit=limit):
            if node["event_id"] not in self.visible:
                break
            result.append(node)
        return result


INSTRUCTIONS = """You are the camera wearer's memory assistant. It is now {day}, {clock}; you only remember what happened before now.
Answer this multiple-choice question about the wearer's own life ("I"/"me"/"we" = the wearer and their housemates).
Search the memory first, using at most 6 tool calls in total. If the memory does not settle it, pick the most plausible option.

Question: {question}

Options:
{options}

End your reply with a final line of exactly the form "Answer: X", where X is one option letter."""


FINAL = """The memory search stopped before an answer was given. Using only these retrieved notes and common sense, pick the most plausible option.
It is now {day}, {clock}.

Question: {question}

Options:
{options}

Retrieved notes:
{notes}

Reply with exactly one line: "Answer: X", where X is one option letter."""


def parse_letter(text: str, options: dict) -> str | None:
    matches = re.findall(r"Answer:\s*\**\s*([A-J])\b", text)
    return matches[-1] if matches and matches[-1] in options else None


def text_of(content) -> str:
    return content if isinstance(content, str) else "\n".join(b.get("text", "") for b in content if isinstance(b, dict))


def thread_graph(args, local: threading.local, snapshot: int) -> dict:
    """Per-thread chat model and embedder, plus one database connection and FAISS index set per snapshot used."""
    if not hasattr(local, "graphs"):
        options = {"thinking_level": args.thinking_level} if args.chat_provider == "google_genai" and args.thinking_level else {}
        local.chat = init_chat_model(args.chat_model, model_provider=args.chat_provider, temperature=0,
                                     max_retries=5, **options)
        local.graphs, local.embedder = {}, None
    if snapshot not in local.graphs:
        db_path, index_path, _ = args.snapshots[snapshot]
        database = Database(db_path)
        if local.embedder is None:
            local.embedder = ActivityEmbedder(**database.setting("embedding_configuration"))
        local.graphs[snapshot] = {"db": database, "index": index_path, "indexes": None, "revision": None}
    return local.graphs[snapshot]


def with_retry(call, attempts: int = 4, base_sleep: int = 10):
    """Retry a chat/API call through a transient outage, then re-raise the last error.

    A single dropped connection once aborted a 500-question run at question 237, so every
    outbound model call in ask_one goes through this -- including the forced-answer fallback,
    which was the unguarded one that actually crashed.
    """
    for attempt in range(attempts):
        try:
            return call()
        except Exception:
            if attempt == attempts - 1:
                raise
            time.sleep(base_sleep * (attempt + 1))


def ask_one(item: dict, args, local: threading.local) -> dict:
    day_number = int(item["query_time"].split(",")[0].strip().removeprefix("DAY"))
    snapshot = snapshot_for(day_number, args.snapshots)
    snapshot_label = args.snapshots[snapshot][2]
    graph = thread_graph(args, local, snapshot)
    retriever = TimeBoundedRetriever(graph["db"], graph["index"], item["identity"],
                                     parse_query_time(item["query_time"]), embedder=local.embedder)
    if graph["indexes"] is not None:
        retriever.indexes, retriever.revision = graph["indexes"], graph["revision"]
    channels, follow = ABLATIONS[args.ablation]
    agent = QueryAgent(retriever, chat_model=local.chat, max_steps=args.max_steps, channels=channels, follow=follow)
    day, clock = (part.strip() for part in item["query_time"].split(","))
    prompt = INSTRUCTIONS.format(day=day, clock=clock, question=item["question"],
                                 options="\n".join(f"{letter}) {text}" for letter, text in item["options"].items()))
    started = time.monotonic()
    with get_usage_metadata_callback() as usage:
        try:
            result = with_retry(lambda: agent.ask(prompt, participant=item["identity"]))
        except Exception as error:  # every retry failed: record it as this question's answer, do not abort the run
            result = {"answer": f"ERROR: {type(error).__name__}: {str(error)[:300]}", "evidence": []}
        graph["indexes"], graph["revision"] = retriever.indexes, retriever.revision
        letter, forced = parse_letter(result["answer"], item["options"]), False
        if letter is None and not result["answer"].startswith("ERROR"):
            # Search limit reached (or no final letter): one tool-free call over what was found.
            notes = "\n".join(f"- [{e['reference']}] {e.get('day', '')} {e['label']}" for e in result.get("evidence", [])[:60]) or "(none)"
            final_prompt = FINAL.format(day=day, clock=clock, question=item["question"], notes=notes,
                options="\n".join(f"{k}) {v}" for k, v in item["options"].items()))
            try:
                reply = with_retry(lambda: local.chat.invoke(final_prompt))
            except Exception as error:
                result["answer"] = f"ERROR: {type(error).__name__}: {str(error)[:300]}"
                letter, forced = None, True
            else:
                letter, forced = parse_letter(text_of(reply.content), item["options"]), True
    tool_calls = result.get("tool_calls", [])
    evidence = result.get("evidence", [])
    return {"example_id": item["example_id"], "p_id": item.get("p_id"), "query_type": item["query_type"],
            "identity": item["identity"], "query_time": item["query_time"],
            "ablation": args.ablation, "snapshot": snapshot_label, "chat_model": args.chat_model,
            "predicted_answer": letter, "correct_answer": item.get("answer"),
            "raw_response": result["answer"][-3000:],
            "tool_sequence": [call["tool"] for call in tool_calls], "tool_call_count": len(tool_calls),
            "tool_calls": tool_calls,
            "retrieved_node_ids": sorted({reference for call in tool_calls for reference in call["returned"]}),
            "retrieved_content": evidence[:60],
            "evidence": evidence[:40],
            "limit_reached": result.get("limit_reached", False), "forced_answer": forced,
            "seconds": round(time.monotonic() - started, 1),
            "tokens": {model: dict(counts) for model, counts in usage.usage_metadata.items()}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("annotations")
    parser.add_argument("--db", help="Single all-days graph; use this or --snapshot-dir")
    parser.add_argument("--index", help="Activity index for --db")
    parser.add_argument("--snapshot-dir", help="Directory of day1-N snapshots from routine_graph.build_snapshots; "
                                               "each question uses the snapshot that does not extend past its day")
    parser.add_argument("--output", default="data/egomemreason")
    parser.add_argument("--chat-model", default="gemini-3.8-flash")
    # Native Gemini: Gemini 3 needs its tool-call thought signatures sent back, which the OpenAI-compatible adapter drops.
    parser.add_argument("--chat-provider", default="google_genai")
    parser.add_argument("--thinking-level", default="low", help="Gemini reasoning level (google_genai only)")
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--ablation", choices=ABLATIONS, default="full", help="Which memory the agent may use (see ABLATIONS)")
    parser.add_argument("--limit", type=int, default=0, help="Answer only this many questions, spread over all question types (pilot)")
    parser.add_argument("--run-name", default=None, help="MLflow run name; default <ablation>_<timestamp>")
    parser.add_argument("--repeat", type=int, default=1, help="Which repeat of this configuration this run is")
    parser.add_argument("--experiment", default="egomemreason_ablation")
    parser.add_argument("--tracking-uri", default=None, help="MLflow tracking URI; default sqlite:///mlflow.db")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args(argv)
    load_dotenv()
    if bool(args.snapshot_dir) == bool(args.db):
        parser.error("Pass either --snapshot-dir or --db/--index, not both")
    if args.snapshot_dir:
        args.snapshots = {last: (db, index, f"day1-{last}")
                          for last, (db, index) in available_snapshots(args.snapshot_dir).items()}
    else:
        if not args.index:
            parser.error("--index is required with --db")
        # One graph for every question: last day 0 makes snapshot_for pick it whatever the question's day is.
        args.snapshots = {0: (args.db, args.index, "single")}
    items = [json.loads(line) for line in Path(args.annotations).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        by_type = {}
        for item in items:
            by_type.setdefault(item["query_type"], []).append(item)
        items = [item for group in zip(*by_type.values()) for item in group][:args.limit]
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    answers_path = output / "answers.jsonl"
    done = {json.loads(line)["example_id"] for line in answers_path.read_text(encoding="utf-8").splitlines()} if answers_path.exists() else set()
    pending = [item for item in items if item["example_id"] not in done]
    print(json.dumps({"questions": len(items), "already_answered": len(items) - len(pending)}), flush=True)
    local, write_lock = threading.local(), threading.Lock()
    monitor = ResourceMonitor()
    with monitor:
        with ThreadPoolExecutor(max_workers=args.workers) as pool, answers_path.open("a", encoding="utf-8") as handle:
            futures = [pool.submit(ask_one, item, args, local) for item in pending]
            for count, future in enumerate(as_completed(futures), 1):
                record = future.result()
                with write_lock:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    handle.flush()
                print(json.dumps({"answered": count, "of": len(pending), "example_id": record["example_id"],
                                  "predicted": record["predicted_answer"], "seconds": record["seconds"]}), flush=True)

    # Submission: every question needs a letter; unparsed answers fall back to a seeded random option and are counted.
    records = {r["example_id"]: r for r in map(json.loads, answers_path.read_text(encoding="utf-8").splitlines())}
    rng = random.Random(0)
    submission, fallback = [], 0
    for item in items:
        letter = records.get(item["example_id"], {}).get("predicted_answer")
        if letter is None:
            letter, fallback = rng.choice(sorted(item["options"])), fallback + 1
        submission.append({"example_id": item["example_id"], "predicted_answer": letter})
    (output / "submission.json").write_text(json.dumps(submission), encoding="utf-8")

    table_path = write_question_table(output, records)
    summary = summarize(records, submission, fallback, monitor, args)
    (output / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if not args.no_mlflow:
        log_run_to_mlflow(summary, args, [answers_path, table_path, output / "submission.json",
                                          output / "run_summary.json"])
    print(json.dumps({"submission": str(output / "submission.json"), "table": str(table_path),
                      "summary": str(output / "run_summary.json"), **summary["metrics"]}), flush=True)


CSV_COLUMNS = ["example_id", "p_id", "query_type", "identity", "query_time", "snapshot", "ablation",
               "chat_model", "predicted_answer", "correct_answer", "tool_sequence", "tool_call_count",
               "retrieved_node_count", "input_tokens", "output_tokens", "seconds", "limit_reached",
               "forced_answer"]


def write_question_table(output: Path, records: dict) -> Path:
    """One flat row per question, next to the full answers.jsonl detail."""
    path = output / "questions.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for record in sorted(records.values(), key=lambda item: item["example_id"]):
            tokens = token_totals(record.get("tokens", {}))
            writer.writerow({**record,
                             "tool_sequence": " > ".join(record.get("tool_sequence", [])),
                             "retrieved_node_count": len(record.get("retrieved_node_ids", [])),
                             "input_tokens": tokens["input_tokens"], "output_tokens": tokens["output_tokens"]})
    return path


def summarize(records: dict, submission: list, fallback: int, monitor: ResourceMonitor, args) -> dict:
    """Run-level metrics: answers, latency, tokens, retrieval behaviour and resource cost."""
    values = list(records.values())
    latencies = [record["seconds"] for record in values] or [0.0]
    tokens = {"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0, "total_tokens": 0}
    for record in values:
        for key, value in token_totals(record.get("tokens", {})).items():
            tokens[key] += value
    answered = [record for record in values if record.get("predicted_answer")]
    graded = [record for record in values if record.get("correct_answer")]
    tool_counts = [record.get("tool_call_count", 0) for record in values] or [0]
    retrieved = [len(record.get("retrieved_node_ids", [])) for record in values] or [0]
    channels, follow = ABLATIONS[args.ablation]
    metrics = {
        "questions": len(submission), "answered": len(answered), "unparsed_fallbacks": fallback,
        "answer_rate": round(len(answered) / max(len(values), 1), 4),
        "limit_reached": sum(1 for record in values if record.get("limit_reached")),
        "forced_answers": sum(1 for record in values if record.get("forced_answer")),
        "latency_mean_s": round(statistics.fmean(latencies), 2),
        "latency_median_s": round(statistics.median(latencies), 2),
        "latency_max_s": round(max(latencies), 2),
        "tool_calls_mean": round(statistics.fmean(tool_counts), 2),
        "retrieved_nodes_mean": round(statistics.fmean(retrieved), 2),
        "input_tokens_per_question": round(tokens["input_tokens"] / max(len(values), 1)),
        "output_tokens_per_question": round(tokens["output_tokens"] / max(len(values), 1)),
        **tokens, **monitor.metrics}
    if graded:
        correct = sum(1 for record in graded if record["predicted_answer"] == record["correct_answer"])
        metrics["accuracy"] = round(100 * correct / len(graded), 2)
        metrics["graded"] = len(graded)
    storage = {}
    for last_day, (db_path, index_path, label) in sorted(args.snapshots.items()):
        if Path(db_path).is_file():
            storage[label] = storage_sizes(db_path, index_path)
    return {"configuration": {"ablation": args.ablation, "channels": list(channels), "follow_edges": follow,
                              "chat_model": args.chat_model, "chat_provider": args.chat_provider,
                              "thinking_level": args.thinking_level, "max_steps": args.max_steps,
                              "workers": args.workers, "repeat": args.repeat, "limit": args.limit,
                              "snapshot_dir": args.snapshot_dir, "db": args.db,
                              "annotations": args.annotations},
            "metrics": metrics,
            "by_query_type": {query_type: count for query_type, count in
                              sorted(Counter(record["query_type"] for record in values).items())},
            "by_snapshot": {snapshot: count for snapshot, count in
                            sorted(Counter(record.get("snapshot", "unknown") for record in values).items())},
            "first_tool": {tool: count for tool, count in
                           sorted(Counter(record["tool_sequence"][0] if record.get("tool_sequence") else "none"
                                          for record in values).items())},
            "memory_construction_storage": storage}


def log_run_to_mlflow(summary: dict, args, artifacts: list):
    mlflow = configure_mlflow(args.experiment, args.tracking_uri)
    name = args.run_name or f"{args.ablation}_run{args.repeat}_{time.strftime('%Y%m%d-%H%M%S')}"
    with mlflow.start_run(run_name=name):
        mlflow.set_tags({"stage": "evaluation", "ablation": args.ablation, "repeat": str(args.repeat),
                         "benchmark": "EgoMemReason",
                         "memory": "snapshots" if args.snapshot_dir else "single_graph"})
        mlflow.log_params({key: ("" if value is None else value)
                           for key, value in summary["configuration"].items()})
        mlflow.log_metrics({key: value for key, value in summary["metrics"].items()
                            if isinstance(value, (int, float)) and not isinstance(value, bool)})
        for label, sizes in summary["memory_construction_storage"].items():
            mlflow.log_metrics({f"storage_{label}_{key}": value for key, value in sizes.items()})
        mlflow.log_dict(summary, "run_summary.json")
        for path in artifacts:
            if Path(path).is_file():
                mlflow.log_artifact(str(path), "run")


if __name__ == "__main__":
    main()
