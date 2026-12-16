"""Stream EgoLife raw videos from Hugging Face into the persistent-event extraction.

Reuses extract_egolife unchanged: the same windows, prompt, validation, checkpointing and outputs.
Only the video source differs. Each window's 30 s clips are downloaded just before they are needed,
a few windows ahead, into a temporary folder that is deleted after the window is processed, so the
~80 GB per participant never has to be stored locally.

    HF_TOKEN=... EXTRACTION_API_KEY=... python -m persistent_memory.egolife_hf_stream \
        --participants A2_ALICE A3_TASHA --output-root data/egolife_hf
"""

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from threading import Lock
import time

import httpx
from huggingface_hub import HfApi, hf_hub_download

from persistent_memory.extract_egolife import (
    EXTRACTION_PROMPT, Batch, ExtractionRunner, GemmaExtractor, Source, atomic_json, build_batches, preprocess,
)
from routine_graph.models import clock_seconds

REPO = "lmms-lab/EgoLife"
PARTICIPANTS = ["A1_JAKE", "A2_ALICE", "A3_TASHA", "A4_LUCIA", "A5_KATRINA", "A6_SHURE"]
CLIP_SECONDS = 30
PREFIX = "hf://"


def remote_inventory(api: HfApi, participant: str, revision: str) -> list[Source]:
    """List a participant's clips without downloading them.

    Start times come from the file names. A clip's length is not known before download, so it is taken
    as 30 s, or less when the next clip starts sooner. On A1_JAKE this matches ffprobe within 2 s for
    99.5% of clips; the rest are short clips before a recording gap. Each window's real end is still
    measured from its downloaded last clip.
    """
    files = [item for item in api.list_repo_tree(REPO, path_in_repo=participant, repo_type="dataset", revision=revision,
                                                 recursive=True, expand=False)
             if item.path.endswith(".mp4") and not item.path.rsplit("/", 1)[-1].startswith(".")]
    clips = []
    for item in files:
        day, name = item.path.split("/")[-2:]
        match = re.fullmatch(r"(DAY\d+)_" + re.escape(participant) + r"_(\d{6})\d{2}\.mp4", name)
        if not match or match[1] != day:
            raise ValueError(f"Unexpected EgoLife filename: {item.path}")
        clips.append((day, clock_seconds(f"{match[2][:2]}:{match[2][2:4]}:{match[2][4:]}"), item))
    if not clips:
        raise ValueError(f"No raw videos found for {participant} in {REPO}@{revision}")
    clips.sort(key=lambda clip: (int(clip[0].removeprefix("DAY")), clip[1], clip[2].path))
    sources = []
    for (day, start, item), following in zip(clips, [*clips[1:], None]):
        duration = CLIP_SECONDS
        if following is not None and following[0] == day:
            duration = min(CLIP_SECONDS, max(following[1] - start, 1))
        # mtime is unused for remote files; the pinned revision in the path makes the manifest reproducible.
        sources.append(Source(f"{PREFIX}{REPO}@{revision}/{item.path}", day, start, duration, item.size, 0))
    return sources


def repo_path(source: Source) -> str:
    return source.path.removeprefix(PREFIX).split("/", 2)[2]


class ClipStreamer:
    """Downloads each window's clips a few windows ahead of the per-day worker, then hands them to preprocess."""

    def __init__(self, groups: dict[str, list[Batch]], staging: Path, revision: str, token: str, fps: float, size: int,
                 lookahead: int = 2, downloads: int = 8):
        self.groups, self.staging, self.revision, self.token = groups, staging, revision, token
        self.fps, self.size, self.lookahead = fps, size, lookahead
        self.pool = ThreadPoolExecutor(max_workers=downloads, thread_name_prefix="hf-download")
        self.futures: dict[tuple[str, int], Future] = {}
        self.lock = Lock()
        shutil.rmtree(staging, ignore_errors=True)  # leftovers from an interrupted run
        staging.mkdir(parents=True)
        self.downloaded_bytes = 0

    def fetch(self, batch: Batch) -> Path:
        folder = self.staging / f"{batch.day}-{batch.index}"
        folder.mkdir(parents=True, exist_ok=True)
        for source in batch.sources:
            for attempt in range(5):
                try:
                    path = Path(hf_hub_download(REPO, repo_path(source), repo_type="dataset", revision=self.revision,
                                                token=self.token, local_dir=folder))
                    if path.stat().st_size != source.size:
                        raise OSError(f"{path.name}: downloaded {path.stat().st_size} bytes, expected {source.size}")
                    break
                except Exception:
                    if attempt == 4:
                        raise
                    time.sleep(5 * 2 ** attempt)
            with self.lock:
                self.downloaded_bytes += source.size
        return folder

    def schedule(self, day: str, index: int):
        with self.lock:
            for ahead in self.groups[day][index:index + self.lookahead + 1]:
                key = (day, ahead.index)
                if key not in self.futures:
                    self.futures[key] = self.pool.submit(self.fetch, ahead)

    def __call__(self, batch: Batch, directory: Path):
        """media_builder for ExtractionRunner: same output as preprocess on local files."""
        self.schedule(batch.day, batch.index)
        folder = self.futures[(batch.day, batch.index)].result()
        try:
            local = []
            for source in batch.sources:
                path = folder / repo_path(source)
                stat = path.stat()
                local.append(replace(source, path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns))
            return preprocess(Batch(batch.day, batch.index, tuple(local)), directory, self.fps, self.size)
        finally:
            shutil.rmtree(folder, ignore_errors=True)
            with self.lock:
                self.futures.pop((batch.day, batch.index), None)

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)
        shutil.rmtree(self.staging, ignore_errors=True)


class ParticipantExtractor(GemmaExtractor):
    """The main extractor names A1_JAKE as the subject; send the streamed participant instead.
    Also waits out rate limits, server errors and network drops instead of stopping the whole run."""

    def __init__(self, participant: str, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.participant = participant

    def complete(self, payload: dict):
        for message in payload["messages"]:
            if isinstance(message["content"], list):
                for item in message["content"]:
                    if item.get("type") == "text":
                        item["text"] = item["text"].replace('"subject": "A1_JAKE"', json.dumps({"subject": self.participant})[1:-1])
        for attempt in range(8):
            try:
                return super().complete(payload)
            except (RuntimeError, httpx.TransportError) as error:
                # Rate limits, server errors and lost connections (e.g. a laptop waking from sleep) are waited out, ~30 min in total.
                transient = isinstance(error, httpx.TransportError) or re.match(r"Model HTTP (429|5\d\d)", str(error))
                if not transient or attempt == 7:
                    raise
                time.sleep(min(15 * 2 ** attempt, 600))


class ParticipantRunner(ExtractionRunner):
    """Names the exported event files after the participant (the main runner always writes A1_JAKE)."""

    def __init__(self, participant: str, *args, **kwargs):
        self.participant = participant
        super().__init__(*args, **kwargs)

    def export(self, store, day: str, complete: bool = False):
        events = store.events(day)
        atomic_json(self.output / "events" / f"persistent_event_{self.participant}_{day}.json", events)
        if complete and self.publish_dir is not None:
            atomic_json(self.publish_dir / f"persistent_event_{self.participant}_{day}.json", events)


def run_participant(participant: str, args, api: HfApi, revision: str, token: str) -> dict:
    output = (Path(args.output_root) / f"egolife_{participant}").resolve()
    output.mkdir(parents=True, exist_ok=True)
    sources = remote_inventory(api, participant, revision)
    atomic_json(output / "source_manifest.json", [asdict(source) for source in sources])
    groups = build_batches(sources, args.batch_seconds)
    configuration = {"participant": participant, "model": args.model, "base_url": args.base_url,
                     "fps": args.fps, "size": args.size, "batch_seconds": args.batch_seconds,
                     "audio": {"sample_rate": 16000, "channels": 1, "bitrate": "32k"},
                     "source": f"{REPO}@{revision}",
                     "source_manifest_hash": hashlib.sha256(json.dumps([asdict(s) for s in sources], sort_keys=True).encode()).hexdigest(),
                     "prompt_hash": hashlib.sha256(EXTRACTION_PROMPT.encode()).hexdigest(), "schema": "ChunkActivities-v2",
                     **({"thinking_level": args.thinking_level} if args.thinking_level else {})}
    print(json.dumps({"phase": "inventory", "participant": participant, "raw_source_clips": len(sources),
                      "batches": {day: len(batches) for day, batches in groups.items()},
                      "download_gb": round(sum(s.size for s in sources) / 1e9, 1),
                      "expected_video_hours": round(sum(s.duration for s in sources) / 3600, 2)}), flush=True)
    streamer = ClipStreamer(groups, output / "streaming", revision, token,
                            args.fps, args.size, lookahead=args.lookahead, downloads=args.downloads)
    api_key = os.environ["EXTRACTION_API_KEY"]
    runner = ParticipantRunner(participant, output, groups, configuration, fps=args.fps, size=args.size, workers=args.workers,
        max_batches=args.max_batches, media_builder=streamer,
        publish_dir=Path(args.publish_dir) if args.publish_dir else None,
        infer_factory=lambda: ParticipantExtractor(participant, args.model, args.base_url, api_key,
                                                   diagnostic_dir=output / "failed_responses", fps=args.fps,
                                                   thinking_level=args.thinking_level))
    try:
        result = runner.run()
    finally:
        streamer.close()
    return {"participant": participant, **result, "downloaded_gb": round(streamer.downloaded_bytes / 1e9, 2)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--participants", nargs="+", default=[p for p in PARTICIPANTS if p != "A1_JAKE"], choices=PARTICIPANTS)
    parser.add_argument("--output-root", default="data/egolife_hf")
    parser.add_argument("--revision", default=None, help="Dataset commit to pin; default is the current main commit")
    parser.add_argument("--base-url", default="https://generativelanguage.googleapis.com/v1beta")
    parser.add_argument("--model", default="gemini-3.8-flash")
    parser.add_argument("--thinking-level", choices=["minimal", "low", "medium", "high"], default="low")
    parser.add_argument("--fps", type=float, default=.25)
    parser.add_argument("--size", type=int, default=320)
    parser.add_argument("--batch-seconds", type=float, default=120)
    parser.add_argument("--workers", type=int, default=7, help="Parallel days per participant (each day is sequential)")
    parser.add_argument("--parallel-participants", type=int, default=1)
    parser.add_argument("--lookahead", type=int, default=2, help="Windows downloaded ahead of each day's worker")
    parser.add_argument("--downloads", type=int, default=8, help="Concurrent clip downloads per participant")
    parser.add_argument("--max-batches", type=int, default=0, help="Stop each participant after this many new windows (pilot)")
    parser.add_argument("--publish-dir")
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 7 or args.parallel_participants < 1 or args.lookahead < 0 or args.downloads < 1:
        parser.error("Use 1..7 workers, and positive participant, lookahead and download counts")
    for name in ("HF_TOKEN", "EXTRACTION_API_KEY"):
        if not os.getenv(name):
            parser.error(f"Set {name}")
    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    revision = args.revision or api.dataset_info(REPO).sha
    with ThreadPoolExecutor(max_workers=args.parallel_participants) as pool:
        futures = [pool.submit(run_participant, participant, args, api, revision, token) for participant in args.participants]
        for future in futures:
            print(json.dumps({"phase": "participant_done", **future.result()}), flush=True)


if __name__ == "__main__":
    main()
