"""Build one routine-graph snapshot per day range (DAY1-2, DAY1-3, ... DAY1-7) and record its construction cost.

Each snapshot is clustered and summarised only from the days it contains, so a question asked on DAY k can be
answered from the snapshot ending on day k. That removes the profile leakage of a single all-7-day graph, whose
habit and routine labels were summarised from days the questioner could not yet have seen.

Each range is seeded by copying the previous range's database, so cached activity embeddings are reused and only
the newly added day is sent to the embedding API. Profiles are always rebuilt from scratch for the range.

    PYTHONPATH=src python -m routine_graph.build_snapshots <events dirs> --output-dir data/snapshots \
        --habit-eps 0.13 --routine-eps 0.16 --max-routine-candidates 0
"""

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.callbacks import get_usage_metadata_callback

from routine_graph.cli import resolve_inputs
from routine_graph.ingestion.ingest import IngestionPipeline
from routine_graph.tracking import (CountingEmbedder, ResourceMonitor, configure_mlflow, storage_sizes,
                                    token_totals)
from routine_graph.utils.embedding import ActivityEmbedder

DAY_PATTERN = re.compile(r"_DAY(\d+)$")


def day_number(path: str) -> int:
    """The recording day of one persistent-event file, from its name or its envelope."""
    match = DAY_PATTERN.search(Path(path).stem)
    if match:
        return int(match[1])
    with open(path, encoding="utf-8") as stream:
        content = json.load(stream)
    day = content.get("day") if isinstance(content, dict) else None
    if not isinstance(day, str) or not day.upper().startswith("DAY") or not day[3:].isdigit():
        raise ValueError(f"Cannot tell which recording day {path} belongs to; name it persistent_event_<P>_DAY<N>.json")
    return int(day[3:])


def snapshot_name(last_day: int) -> str:
    return f"day1-{last_day}"


def build_one(paths: list[str], last_day: int, args, previous_db: Path | None) -> dict:
    """Ingest DAY1..last_day into its own snapshot and return the construction-cost record."""
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    name = snapshot_name(last_day)
    db_path = output / f"{name}.db"
    index_path = output / f"{name}.faiss"
    selected = sorted(path for path in paths if day_number(path) <= last_day)
    if not selected:
        raise ValueError(f"No input files for {name}")

    if previous_db is not None and previous_db.is_file() and not db_path.is_file():
        # Seeding reuses the cached activity embeddings, so only the newly added day is embedded again.
        shutil.copyfile(previous_db, db_path)

    embedder = CountingEmbedder(ActivityEmbedder(args.embedding_model, provider=args.embedding_provider,
                                                 base_url=args.embedding_base_url, dimensions=args.embedding_dim))
    monitor = ResourceMonitor()
    try:
        with monitor, get_usage_metadata_callback() as usage:
            with IngestionPipeline(
                    db_path=str(db_path), index_path=str(index_path), embedder=embedder,
                    summarize_model=args.chat_model, summarize_model_provider=args.chat_provider,
                    habit_eps=args.habit_eps, habit_min_samples=args.habit_min_samples,
                    routine_eps=args.routine_eps, routine_min_samples=args.routine_min_samples,
                    min_days=args.min_days, temporal_weight=args.temporal_weight,
                    max_sequence_length=args.max_sequence_length,
                    max_routine_candidates=args.max_routine_candidates) as pipeline:
                activities, sequences = pipeline.run(selected)
                counts = {"activities": activities, "subsequences": sequences,
                          "habits": len(pipeline.db.get_habits()), "routines": len(pipeline.db.get_routines())}
    finally:
        embedder.embedder.close()

    record = {"snapshot": name, "last_day": last_day, "input_files": len(selected),
              "db": str(db_path), "index": str(index_path), **counts, **monitor.metrics,
              **embedder.metrics, **token_totals(usage.usage_metadata),
              **storage_sizes(str(db_path), str(index_path))}
    record["llm_token_details"] = {model: dict(values) for model, values in usage.usage_metadata.items()}
    return record


def log_to_mlflow(mlflow, record: dict, args):
    with mlflow.start_run(run_name=f"construct_{record['snapshot']}", nested=True):
        mlflow.set_tags({"stage": "memory_construction", "snapshot": record["snapshot"]})
        mlflow.log_params({
            "snapshot": record["snapshot"], "last_day": record["last_day"],
            "input_files": record["input_files"], "summarize_model": args.chat_model,
            "summarize_provider": args.chat_provider, "embedding_model": args.embedding_model or
            os.getenv("EMBEDDING_MODEL", "qwen3-embedding-8b"),
            "habit_eps": args.habit_eps, "habit_min_samples": args.habit_min_samples,
            "routine_eps": args.routine_eps, "routine_min_samples": args.routine_min_samples,
            "min_days": args.min_days, "temporal_weight": args.temporal_weight,
            "max_sequence_length": args.max_sequence_length,
            "max_routine_candidates": args.max_routine_candidates})
        mlflow.log_metrics({key: value for key, value in record.items()
                            if isinstance(value, (int, float)) and not isinstance(value, bool)})
        mlflow.log_dict(record, f"construction/{record['snapshot']}.json")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", help="JSON files, quoted glob patterns, or input directories")
    parser.add_argument("--output-dir", default="data/snapshots")
    parser.add_argument("--min-day", type=int, default=2, help="First snapshot's last day; profiles need two days")
    parser.add_argument("--max-day", type=int, default=7)
    parser.add_argument("--skip-existing", action="store_true", help="Leave an already built snapshot alone")
    parser.add_argument("--no-seed", action="store_true", help="Build each range from empty instead of copying the previous one")
    parser.add_argument("--embedding-model", default=None)
    parser.add_argument("--embedding-provider", default="openai-compatible")
    parser.add_argument("--embedding-base-url", default=None)
    parser.add_argument("--embedding-dim", type=int, default=None)
    parser.add_argument("--chat-model", default=os.getenv("ROUTINE_CHAT_MODEL", "google/gemini-3.6-flash"))
    parser.add_argument("--chat-provider", default=os.getenv("ROUTINE_CHAT_PROVIDER", "openrouter"))
    parser.add_argument("--habit-eps", type=float, default=0.13)
    parser.add_argument("--habit-min-samples", type=int, default=5)
    parser.add_argument("--routine-eps", type=float, default=0.16)
    parser.add_argument("--routine-min-samples", type=int, default=5)
    parser.add_argument("--min-days", type=int, default=2)
    parser.add_argument("--temporal-weight", type=float, default=0.5)
    parser.add_argument("--max-sequence-length", type=int, default=5)
    parser.add_argument("--max-routine-candidates", type=int, default=0)
    parser.add_argument("--experiment", default="routine_graph_construction")
    parser.add_argument("--tracking-uri", default=None, help="MLflow tracking URI; default sqlite:///mlflow.db")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args(argv)
    load_dotenv()

    if args.min_day < 2 or args.max_day < args.min_day:
        parser.error("Use --min-day of at least 2 (profiles need two distinct days) and --max-day >= --min-day")
    paths = resolve_inputs(args.inputs)
    days = sorted({day_number(path) for path in paths})
    print(json.dumps({"input_files": len(paths), "days_present": days}), flush=True)

    mlflow = None if args.no_mlflow else configure_mlflow(args.experiment, args.tracking_uri)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "snapshots.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}

    parent = mlflow.start_run(run_name=f"build_snapshots_day1-{args.min_day}..{args.max_day}") if mlflow else None
    try:
        previous_db = None
        for last_day in range(args.min_day, args.max_day + 1):
            name = snapshot_name(last_day)
            db_path = output / f"{name}.db"
            if args.skip_existing and db_path.is_file() and name in manifest:
                print(json.dumps({"snapshot": name, "status": "skipped"}), flush=True)
                previous_db = db_path
                continue
            print(json.dumps({"snapshot": name, "status": "building"}), flush=True)
            record = build_one(paths, last_day, args, None if args.no_seed else previous_db)
            manifest[name] = record
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            if mlflow:
                log_to_mlflow(mlflow, record, args)
            print(json.dumps({key: value for key, value in record.items()
                              if key != "llm_token_details"}), flush=True)
            previous_db = db_path
    finally:
        if parent is not None:
            mlflow.end_run()

    print(json.dumps({"manifest": str(manifest_path), "snapshots": sorted(manifest)}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
