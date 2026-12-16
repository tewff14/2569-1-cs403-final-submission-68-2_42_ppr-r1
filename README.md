# Routine Graph

Discovering and querying daily habits and routines from week-long egocentric video.

Routine Graph turns a week of egocentric recordings into a queryable memory. Video is first reduced to timestamped
activity text. Activities are then clustered into two kinds of recurring-behaviour profile while links to the
observations that support them are kept, so every answer can be traced back to the activities it came from. A
tool-calling agent answers questions over three retrieval channels: activities, habits, and routines.

A **habit** is a recurring individual activity. A **routine** is a recurring ordered activity subsequence. Each
profile belongs to one participant and requires evidence from at least two distinct recording days. DBSCAN noise
remains available as individual activities.

Evaluated on the **EgoMemReason** benchmark (500 multiple-choice questions over EgoLife: 6 participants, 7 days
each, about 265 hours of video): **46.0% overall accuracy**, 6.4 points above the strongest published baseline.

## CS403 final submission (project 68-2_42_ppr-r1)

Senior project, Computer Science, Faculty of Science and Technology, Thammasat University, semester 1/2569:
*Inferring Individual Daily Routine Patterns from Lifelog Images Using Temporal Activity Graphs*.

| Path | Contents |
|---|---|
| [`final_reports/`](final_reports/) | The signed final report (`69-1_CS403_68-2_42_ppr-r1.pdf`) and the Thai and English abstracts (UTF-8 text) |
| [`demo/`](demo/) | `69-1_CS403_68-2_42_ppr-r1_demo_link.txt`: link to the installation and usage demo video |
| [`routine-graph/`](routine-graph/) | The program: source code, scripts, tests, docs and results, laid out as in [Repository layout](#repository-layout) |

To install and try the program: [Setup](#setup), then [Quick start](#quick-start) and [Dashboard](#dashboard).

## Results

Accuracy (%) on EgoMemReason, single runs at an agent step budget of 15. Baselines are as published by the
benchmark authors.

| Method | State tracking | Counting | Ordering | Linking | Spatial | Activity pattern | **Overall** |
|---|---|---|---|---|---|---|---|
| Random | 19.6 | 16.7 | 11.1 | 17.3 | 19.3 | 19.2 | 16.8 |
| GPT-5 | 29.0 | 42.0 | 20.0 | 18.0 | 32.0 | 28.0 | 27.8 |
| Gemini-3-Flash (best baseline) | 46.0 | 28.0 | 36.0 | 44.0 | 44.0 | 44.0 | 39.6 |
| Qwen-3-VL-32B | 35.0 | 46.0 | 28.0 | 27.0 | 50.0 | 46.0 | 36.8 |
| AVP | 34.0 | 42.0 | 31.0 | 27.0 | 38.0 | 34.0 | 34.0 |
| *Ours:* activity search only | 40.0 | 32.0 | 69.0 | 38.0 | 26.0 | 42.0 | 42.6 |
| *Ours:* + next edges | 42.0 | 36.0 | 68.0 | 34.0 | 24.0 | 52.0 | 43.6 |
| *Ours:* + habits | 45.0 | 32.0 | 66.0 | 32.0 | 24.0 | 50.0 | 42.4 |
| *Ours:* + routines | 43.0 | 38.0 | 70.0 | 35.0 | 26.0 | 52.0 | 45.0 |
| *Ours:* **full system** | 43.0 | 34.0 | **76.0** | 33.0 | 30.0 | **58.0** | **46.0** |

Read these numbers with four qualifications, each supported in `reports/`:

- **The comparison is not modality-matched.** Baselines read the video; this system reads text extracted from the
  video beforehand. The questions and answer key are identical, but part of the ordering advantage is that a
  timestamped timeline survives extraction better than it survives a long video context.
- **The channel ablation does not separate on the overall metric.** Re-running one configuration unchanged moves
  overall accuracy by about 1 point typically and 2.8 points at worst, even at temperature 0, and 500 binomial
  trials at p≈0.44 carry a 95% interval of ±4.3 points. The differences between the five ablation rows above are
  inside that noise floor.
- **One effect does clear the noise floor**, and it is localised: on activity-pattern questions the full system
  beat activity-search-alone in 5 of 5 budget-matched pairs, mean +14.8 points (one-sided sign test p = 0.031).
  Because that category is 50 of 500 questions, the gain is worth about 1.5 points overall — real, but too small
  for the overall column to resolve. The agent step budget is the other manipulation with an effect larger than
  the noise (39.9% at a budget of 5 against 43.3–43.9% at 10–20).
- **Two categories sit below the baselines in every run**: spatial preference (30.0 vs 50.0) and temporal counting
  (34.0 vs 50.0). An activity stores its location as free text, so ranking places by preference requires the agent
  to aggregate over retrieved prose rather than query a structured field. This is a property of the
  representation, not noise.

Accuracy cannot be recomputed locally: the answer key is held out and scoring goes through the benchmark's own
endpoint (see [Stage 4](#stage-4--score-and-report)).

## Repository layout

```
README.md                   this file
final_reports/              signed report PDF, Thai and English abstracts
demo/                       link to the demo video
routine-graph/              the program; run every command from this folder
  README.md                 short pointer back to this file
  pyproject.toml, uv.lock   dependencies, pinned
  .env.example              template for the API keys in .env
  src/routine_graph/        the system itself
    cli.py                  `routine-graph` command: ingest, search, ask, chat, show, timeline, stats
    chat.py                 interactive terminal chat with the agent (`routine-graph chat`)
    models.py               activity, subsequence and profile types
    ingestion/              ingest.py pipeline; habit_clustering.py; routine_clustering.py (DTW + DBSCAN)
    database/               sqlite_controller.py (source of truth), faiss_controller.py, indexes.py
    retrieval.py            the three retrieval channels, plus evidence traversal
    agent/                  query_agent.py (tool-calling QA loop), summarize_agent.py (profile text)
    dashboard/              local web UI: graph explorer and question box (server.py, static/index.html)
    utils/                  embedding.py; k_distance.py (DBSCAN eps tuning plots)
    build_snapshots.py      builds one graph per day range (days 1-2 ... 1-7) for leak-free evaluation
    eval_egomemreason.py    time-bounded EgoMemReason evaluation and the five ablation configurations
    tracking.py             MLflow setup, resource accounting, storage measurement
  src/persistent_memory/    video -> activity text extraction
    extract_egolife.py      local extraction from raw EgoLife video
    egolife_hf_stream.py    the same extractor over clips streamed from Hugging Face
  src/dataset/              EgoLife and HD-EPIC dataset loaders
  scripts/                  experiment orchestration and analysis
    run_ablation_matrix.sh  one sweep: five ablations at one step budget, resumable
    finish_matrix.sh        runs the remaining sweeps in sequence
    score_submissions.py    scores every run against the held-out key via the benchmark endpoint
    analyse_results.py      aggregates the run directories into report_data.json
    make_report.py          builds reports/routine_graph_ablation_report.pdf
    backfill_traces.py      rebuilds MLflow traces from answers.jsonl
    audit/                  leak_audit.py, label_leak.py, day1_check.py -- evaluation integrity checks
  reports/                  results of record: scores CSVs, leakage.json, figures, results_chapter.tex
  tests/                    unittest suite (50 tests)
  examples/                 two-day synthetic input for a smoke test
```

### Not in version control

`.gitignore` keeps generated data, experiment tracking and the thesis sources out of git. A clone contains the
code, scripts, tests, docs, the example input, `reports/` and the submission folders. These stay on the author's
machine only (paths inside `routine-graph/` unless shown at the root):

| Path | Size | What it is |
|---|---|---|
| `data/` | ~600 MB | Extracted events, graph databases, FAISS indexes, snapshots, all run outputs |
| `mlflow.db`, `mlruns/` | ~360 MB | MLflow backend store and artifacts for every tracked run |
| `paper/` (root) | ~26 MB | Thesis PDF and LaTeX sources (`paper/thesis/`), figures, references, related work |
| `archive/` (root) | ~14 MB | Superseded runs and earlier document revisions, kept for provenance |

`data/` is not in the repository (about 600 MB, and derived from the EgoLife dataset, which is distributed under
its own licence). The [Quick start](#quick-start) example needs none of it. To reproduce the experiment from a
clone, obtain EgoLife and run the stages below from Stage 1.

## Setup

Python 3.11+ and [uv](https://docs.astral.sh/uv/). **Every command in this README runs from the
`routine-graph/` folder**, where `pyproject.toml` is; all paths (`data/`, `reports/`, `scripts/`, ...) are
relative to it.

```sh
git clone <repository-URL>
cd <repository-folder>/routine-graph
uv sync
cp .env.example .env     # then fill in the keys you need
```

If `.env` already exists, add the example's missing settings rather than replacing it.

Keys are read from `.env` and never hard-coded. Which ones you need depends on how far you re-run:

| Variable | Needed for |
|---|---|
| `EMBEDDING_API_KEY`, `EMBEDDING_BASE_URL`, `EMBEDDING_MODEL` | Any ingestion or retrieval (OpenAI-compatible embedding endpoint) |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL` | Alternative names the embedding and chat clients also accept |
| `OPENROUTER_API_KEY` | The default summary and question-answering models |
| `EXTRACTION_API_KEY` | Stage 1, video extraction |
| `HF_TOKEN` | Stage 1 when streaming EgoLife clips from Hugging Face |
| `QWEN_API_KEY`, `QWEN_BASE_URL` | Stage 3, the ablation matrix as it was run (`scripts/run_ablation_matrix.sh`) |
| `GOOGLE_API_KEY` | Stage 3 with the native Gemini provider |

Embeddings default to `qwen3-embedding-8b` (4,096 dimensions); `EMBEDDING_MODEL=qwen3-embedding-4b` selects a
smaller model. Dimensions are inferred from responses unless requested with `--embedding-dim`. Query embeddings
include Qwen retrieval instructions. Chat models are configurable with `--chat-model` / `--chat-provider` or
`ROUTINE_CHAT_MODEL` / `ROUTINE_CHAT_PROVIDER`.

### Dependencies not declared in `pyproject.toml`

Four packages are used through `uv run --with ...` rather than being project dependencies, as the commands below
show. Declaring them is a one-line change to `pyproject.toml`, deliberately not made because re-resolving the
lock file on this machine has previously replaced working binary wheels:

| Package | Used by |
|---|---|
| `huggingface_hub` | `persistent_memory.egolife_hf_stream`, `tests/test_hf_stream.py` |
| `langchain-openai` | Ingestion and evaluation against OpenAI-compatible endpoints |
| `langchain-google-genai` | Evaluation with the native Gemini provider |
| `gradio_client` | `scripts/score_submissions.py` |
| `reportlab` | `scripts/make_report.py` |

### Platform

Everything, including Stage 1, runs on Windows, macOS and Linux; Stage 1 also needs `ffmpeg` on `PATH`. On
Windows, use Git Bash for the commands in this README, and if Smart App Control (or another App Control policy) is
on, it can block the native libraries (`faiss`, `scikit-learn`) with "DLL load failed"; turn it off or use WSL.

The extractor holds a lock on `run.lock` in its output folder for the whole run (`fcntl` on macOS/Linux,
`msvcrt` on Windows), so a second extraction started on the same folder stops at once instead of paying for the
same windows twice and interleaving writes. The lock is released when the process ends, even after a crash. On the author's machine the extracted events are kept in `data/` (not in the repository), so Stages 2–4
can start from them there.

## Quick start

A two-day synthetic example is included, and needs no video and no extraction:

```sh
# Small examples need a lower density threshold than the default of five.
uv run routine-graph ingest examples --habit-min-samples 2 --routine-min-samples 2 \
    --habit-eps 0.1 --routine-eps 0.1

uv run routine-graph stats
uv run routine-graph search 'drinking coffee' --channel habit --participant A1_JAKE
uv run routine-graph show routine 0 --participant A1_JAKE
uv run routine-graph timeline 1 --direction after
uv run routine-graph ask 'What do I usually do after drinking coffee?' --participant A1_JAKE

# Talk to the agent interactively; --trace prints each tool call it makes.
uv run routine-graph chat --participant A1_JAKE --trace
```

In `chat`, each question gets a full agent run, and the last three exchanges are passed along so follow-ups such
as "and after that?" resolve; evidence is still retrieved afresh for every answer. Commands: `/participant ID`,
`/people`, `/trace`, `/evidence` (nodes behind the last answer), `/clear`, `/help`, `/quit`.

All commands except `chat` print JSON. `--db` and `--index` (after the subcommand) override `data/routine_graph.db` and
`data/events.faiss`. The module entry point is equivalent: `uv run python -m routine_graph --help`.

`search --channel all` searches the three channels separately; filtering applies before the top results are
selected. `show` traverses profile-to-activity links and returns routine subsequence IDs and step positions, with
`--limit` / `--offset` for pagination. `timeline` follows start-time order within one participant/day. Overlapping
events keep that order; a next link does not assert that the earlier event ended first. `show`, `timeline` and
`stats` need no chat model, and the first two also work without an embedding key.

`ask` uses bounded LangChain tool calls to search channels, inspect supporting evidence and follow activity order.
With multiple participants, pass `--participant`. Answers cite node IDs and the JSON includes the nodes observed
during retrieval. Similarity scores measure embedding proximity, not confidence or frequency.

## Dashboard

A local web page for exploring a built graph and asking questions about it. It uses only the standard library's
HTTP server, so it needs nothing beyond `uv sync`. Build a graph first (the Quick start example is enough), then:

```sh
uv run python -m routine_graph.dashboard
# Routine Graph dashboard on http://127.0.0.1:8765
```

Open <http://127.0.0.1:8765> in a browser. Choose a participant to draw the routine → habit → activity graph;
click a node to see its record and the evidence it links to; type a question to run the same agent as
`routine-graph ask` (this needs the chat and embedding keys in `.env`). Options: `--db`, `--index` (default
`data/routine_graph.db`, `data/events.faiss`), `--chat-model`, `--chat-provider`, `--max-steps`, `--host`, `--port`.
Stop it with Ctrl+C.

## Input format

The extractor writes `persistent_event_<PARTICIPANT>_<DAY>.json`, for example
`persistent_event_A1_JAKE_DAY1.json`:

```json
[
  {
    "label": "drinking coffee",
    "description": "The participant drinks coffee from a mug in the kitchen.",
    "start_time": "08:00:00",
    "end_time": "08:10:00",
    "location": "kitchen",
    "interacted_objects": ["mug"],
    "date": "2026-11-02"
  }
]
```

Only `label`, `description`, `start_time` and `end_time` are required. Times are local `HH:MM:SS`; an end earlier
than the start represents crossing midnight. Optional context and additional fields are preserved. Participant
names may contain underscores. JSON order identifies each event within its source file; activities are ordered
chronologically for sequence discovery.

Each source holds one participant's activities for one recording day; the following day is a separate input. An
activity ending after midnight keeps its source day membership and does not join two daily timelines.

An alternative envelope permits arbitrary filenames and a date shared by all events:

```json
{ "participant": "A1_JAKE", "day": "DAY1", "date": "2026-11-02", "events": [] }
```

`DAY1` alone does not identify a calendar weekday; weekday statistics come only from supplied dates. An empty list
replaces that participant/day with no observations. A corrected file replaces the same participant/day, removing
trailing activities absent from the correction. Reordering or inserting source events can change which observation
an index-based event ID identifies; profile and subsequence IDs are local to a rebuilt snapshot.

## Reproducing the experiment

Four stages. Each writes under `data/`, is resumable, and can be started from the committed output of the stage
before it.

### Stage 1 — extract activities from video

Any OS, with `ffmpeg` on `PATH` (see Platform). Reduces raw EgoLife video to one linear timeline per participant/day: at
most one ongoing activity, never overlapping. Defaults are 120-second windows within a single participant/day and
continuous recording segment, 0.25 video fps, a 320-pixel maximum frame dimension preserving aspect ratio, and
mono 16 kHz / 32 kbps MP3 audio.

```sh
# Verify one real window before committing to a full run.
EXTRACTION_API_KEY=... PYTHONPATH=src uv run python -m persistent_memory.extract_egolife \
    --max-batches 1 --workers 1

# A1_JAKE from local video.
EXTRACTION_API_KEY=... PYTHONPATH=src uv run python -m persistent_memory.extract_egolife \
    --output data/egolife_A1_JAKE_linear \
    --base-url https://generativelanguage.googleapis.com/v1beta \
    --model gemini-3.8-flash --thinking-level low --workers 7

# A2-A6 streamed from Hugging Face (lmms-lab/EgoLife).
HF_TOKEN=... EXTRACTION_API_KEY=... PYTHONPATH=src uv run --with huggingface_hub \
    python -m persistent_memory.egolife_hf_stream \
    --participants A2_ALICE A3_TASHA A4_LUCIA A5_KATRINA A6_SHURE \
    --output-root data/egolife_hf --workers 7
```

Use one worker per day; windows within a day are processed sequentially with carried activity state.
`extraction.sqlite` commits each model response and raw-file coverage before continuing, and `progress.json`
reports completion against the full input inventory, so the same command resumes after interruption. Event JSON
lands in `<output>/events/`.

At a recording gap or the end of a day, ongoing observations are retained with `end_observed: false` and an
`end_reason`; these boundaries do not assert that the real activity ended. A model or preprocessing failure stops
coverage advancement, and completion requires every raw source file to be accounted for.

What was actually run: Gemini 3.8 Flash at `--thinking-level low`, all 6 participants × 7 days, every clip
processed, 0 overlaps, 97–100% of footage labelled (A4_LUCIA DAY7: 91%). Cost about $57.
`data/model_comparison/SUMMARY.md` records a three-model extraction comparison on three A1_JAKE DAY1 windows.

### Stage 2 — build the graph

Because every benchmark question carries a query time, the evaluation does not use one whole-week graph. Six
graphs are built, one per day boundary, each clustered and summarised only from the days it contains:

```sh
PYTHONPATH=src uv run --with langchain-openai python -m routine_graph.build_snapshots \
    data/egolife_A1_JAKE_linear/events data/egolife_hf/egolife_A2_ALICE/events \
    ... \
    --output-dir data/snapshots \
    --habit-eps 0.13 --routine-eps 0.16 --max-routine-candidates 0
```

Each range is seeded by copying the previous one, so cached activity embeddings are reused and only the new day is
sent to the embedding API; profiles are always rebuilt from scratch for the range. Building all six cost 706,387
tokens and 1.39 hours.

| Snapshot | Activities | Subsequences | Habits | Routines | Storage | Questions answered |
|---|---|---|---|---|---|---|
| Days 1–2 | 718 | 2,752 | 5 | 4 | 24.7 MB | 37 |
| Days 1–3 | 1,158 | 4,452 | 19 | 20 | 40.6 MB | 51 |
| Days 1–4 | 1,580 | 6,080 | 24 | 29 | 55.4 MB | 51 |
| Days 1–5 | 1,951 | 7,504 | 28 | 38 | 68.4 MB | 67 |
| Days 1–6 | 2,372 | 9,128 | 30 | 41 | 82.9 MB | 86 |
| Days 1–7 | 2,661 | 10,224 | 36 | 46 | 93.0 MB | 208 |

A single all-days graph can still be built with the ordinary CLI, and is what `data/egolife_all_linear.db` is:

```sh
PYTHONPATH=src uv run --with langchain-openai python -m routine_graph ingest <6 events dirs> \
    --db data/egolife_all_linear.db --index data/egolife_all_linear.faiss \
    --max-routine-candidates 0 --habit-eps 0.13 --routine-eps 0.16
```

DTW takes roughly 3–7 minutes per participant. Ingestion and summaries cost under $1.

### Stage 3 — evaluate on EgoMemReason

`data/egomemreason/annotations_public.jsonl` holds the v1.1 questions. One sweep is five ablation configurations
at one step budget:

```sh
scripts/run_ablation_matrix.sh 15 1          # budget 15, replicate 1, all five ablations
scripts/run_ablation_matrix.sh 20 2          # the noise-floor replicate
scripts/run_ablation_matrix.sh 10 1 habit full   # only these ablations
```

The script reads `QWEN_API_KEY` / `QWEN_BASE_URL` from `.env`, defaults to `qwen4-max`, relaunches a run that
exits non-zero (the eval resumes from its own `answers.jsonl`), and treats `run_summary.json` — not the exit
status — as the completion signal. Output goes to `data/egomemreason/ablation_snap/<ablation>_steps<NN>_rep<N>/`.
A directory must never mix step budgets, which is why the budget is part of its name.

One configuration directly:

```sh
PYTHONPATH=src uv run --with langchain-openai python -m routine_graph.eval_egomemreason \
    data/egomemreason/annotations_public.jsonl \
    --snapshot-dir data/snapshots --output data/egomemreason/ablation_snap/full_steps15_rep1 \
    --chat-provider openai --chat-model qwen4-max \
    --ablation full --max-steps 15 --workers 6
```

The five `--ablation` values differ only in which retrieval tools the agent is given: `activity` (search alone),
`next` (+ timeline edges), `habit`, `routine` (either profile channel added), `full` (all channels).

`--max-steps` is LangGraph's recursion limit and counts supersteps, not tool calls; the model may emit several
calls per turn. At 15 it is effectively not binding (2 of 2,500 questions reached it). The agent stops on its own
after 5.6–6.1 tool calls and 25–29 nodes read per question.

Time bounding is enforced at retrieval: activities are visible only if they started before the question's
`query_time`, and a profile only if its activities before that time span at least two distinct days, with
observation and day counts recomputed from those activities alone. Building one graph per day boundary removes a
further leak present in an earlier version of this experiment, where a single whole-week graph let profile text
describe days the questioner had not yet reached. The full matrix of 25 runs cost about $8 per 500-question run.

### Stage 4 — score and report

```sh
# Accuracy against the held-out key, via the benchmark's scoring endpoint.
uv run --no-project --with gradio_client python scripts/score_submissions.py

# Or score one run only (written to reports/scores/demo/, leaving the results of record alone).
uv run --no-project --with gradio_client python scripts/score_submissions.py --run full_steps15_rep1

# Aggregate the run directories, then build the report PDF.
uv run python scripts/analyse_results.py
uv run --with reportlab python scripts/make_report.py
```

`score_submissions.py` verifies by checksum that the local annotations match the published v1.1 file before
scoring, because the score depends on the option-letter mapping the benchmark reshuffled in v1.1. The endpoint
validates a submission and returns per-category accuracy immediately; it persists nothing and publishes nothing,
and is limited to 5 scorings per Hugging Face user per 24 hours. Appearing on the public leaderboard is a separate
manual request to the maintainer.

Outputs land in `reports/`: `scores/egomemreason_scores.csv` (per run, per category), `report_data.json`,
`figures/`, `routine_graph_ablation_report.pdf` and `results_chapter.tex`.

## Discovery and tuning

- Habits use DBSCAN on normalized semantic embeddings plus weighted sine/cosine coordinates for both start and end
  time. Routines use the same features in ordered subsequence matrices, compared by a custom DTW with mean cosine
  distance along its alignment path.
- `--temporal-weight` defaults to `0.5`; `0` disables temporal influence. Midnight wraps naturally, so 24:00 and
  00:00 are adjacent.
- `--habit-eps`, `--routine-eps`, `--habit-min-samples` and `--routine-min-samples` control DBSCAN. Density counts
  observations including the point itself. `--min-days` is an additional recurrence filter, defaults to `2`, and
  cannot be lower than `2`. The reported configuration is `--habit-eps 0.13 --routine-eps 0.16` with
  `min_samples 5`.
- Sequences that share an activity are given the maximum distance (2.0). Without this, routine DBSCAN either finds
  nothing or merges everything, because almost all nearest neighbours are overlapping stretches from the same day.
- The longest possible sequence is one participant's complete day event sequence. `--max-sequence-length` defaults
  to `5`; `0` generates all contiguous subsequences of at least two activities. Windows and chronological graph
  links never cross participant/day boundaries, even when an activity ends after midnight: days `[a, b]` and
  `[c, d]` yield `[a, b]` and `[c, d]`, never `[b, c]` or `[a, b, c, d]`.
- All-pairs DTW is quadratic in the number of candidate subsequences. `--max-routine-candidates` defaults to `2000`
  per participant and stops oversized runs with an actionable error; `0` disables the guard. This is a
  small-dataset implementation, not a validated million-node ingestion system.
- A routine's observation count counts matched subsequences, which can overlap. Its day count is distinct
  supporting recording days. Neither is a claim about behaviour outside the recordings.
- Summaries use bounded, day-balanced samples and bounded context. Exact observation and day counts and temporal
  statistics are stored separately. Weekday counts describe supported occurrences, not recording coverage or
  probabilities.
- Routine coverage is low: only 3–14% of subsequences fall in a routine at eps 0.16, and in an eps sweep on
  A3_TASHA, 0.18 already begins chaining clusters together. Per-participant tuning is possible but was not used.

Tuning plots for one participant, from the features saved at ingestion:

```sh
PYTHONPATH=src uv run python -m routine_graph.utils.k_distance \
    --db data/egolife_all_linear.db --faiss data/egolife_all_linear.faiss \
    --participant A1_JAKE --min_samples 5 --output output
```

## Persistence and failure behaviour

SQLite holds observations, membership links, summaries, temporal statistics, embedding provenance and vectors. Its
`graph_edges` view exposes chronological `next` links, habit `occurrence` links and routine `step` links carrying
subsequence IDs and positions.

Each ingestion publishes its SQLite changes in one transaction; invalid input or a model failure rolls that run
back. Unchanged activity embeddings are cached by content and model configuration, while profiles and their
summaries are rebuilt on every run. Changing the embedding model or dimensions rebuilds embeddings consistently.

FAISS indexes for activities, habits and routines are derived caches. A revision manifest detects outdated
indexes; missing, stale or unreadable caches are rebuilt from committed SQLite vectors. A cache-write failure
after the SQLite commit still leaves a recoverable committed snapshot. Retrieval rejects a model that differs from
the stored embedding configuration. Existing databases receive additive schema migrations preserving event IDs.

## Experiment tracking

Construction and evaluation runs log parameters, metrics, token counts and resource use to MLflow. MLflow 3.18 put
the `./mlruns` file store into maintenance mode, so the local backend is a SQLite file:

```sh
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Pass `--tracking-uri` to override it, or `--no-mlflow` to disable tracking. Because embeddings and summaries are
remote API calls, no GPU is involved; `peak_rss_mb` and `cpu_seconds` measure this process and its children only.

The ablation runs predate MLflow Tracing, so `scripts/backfill_traces.py` rebuilds one trace per question from
each run's `answers.jsonl`. Its docstring states exactly which parts of those traces are measured, which are
synthetic (trace placement on the clock) and which were never recorded (per-tool-call timing); every span carries
a `timing` attribute saying which applies.

## Validation

```sh
PYTHONPATH=src uv run --with huggingface_hub python -m unittest discover -s tests -v
```

50 tests over real SQLite, FAISS, clustering, CLI commands and the LangChain tool loop, using deterministic
embedding and chat substitutes. Embedding HTTP requests are checked against mocked responses, covering request
format, batching, response order, missing credentials and invalid vectors. No API keys or model downloads are
needed.

All 50 pass on Windows, macOS and Linux.

### Evaluation integrity

`scripts/audit/` re-checks the completed runs independently of the code that produced them:

```sh
uv run python scripts/audit/leak_audit.py data/egomemreason/ablation_snap
uv run python scripts/audit/label_leak.py data/egomemreason/ablation_snap
uv run python scripts/audit/day1_check.py data/egomemreason/ablation_snap
```

`leak_audit.py` applies three independent checks per answered question: the snapshot used must contain no day
after the question's day; every retrieved activity must have started strictly before `query_time`; every retrieved
habit or routine must have at least two distinct visible days before it. Results over all 25 runs
(`reports/leakage.json`, 12,500 questions, 311,456 activity references): **0 activity leaks, 0 profile leaks, 0
offending DAY1 records.**

One residual exposure is quantified rather than claimed absent. `label_leak.py` measures it: a profile's label and
description are written once per snapshot from its full cluster, which can include member activities occurring
later on the question's own day. Of 18,512 profile references shown to the agent, 4,673 carried text summarised
partly from after the cutoff, and in every one of those cases the later members were on the same day as the
question.

## Known limitations

- Spatial preference and temporal counting fall below the baselines in every run, for representational reasons
  (free-text location) rather than noise.
- Differences between the five retrieval configurations are not resolvable on the 500-question overall metric at
  this sample size; only the activity-pattern category effect and the step-budget effect clear the noise floor.
- Accuracy depends on a held-out answer key reachable only through the benchmark's endpoint, rate-limited to 5
  scorings per user per 24 hours, so local iteration on accuracy is not possible.
- Routine coverage is low (3–14% of subsequences), and eps is tuned globally rather than per participant.
- DTW is quadratic in candidate subsequences; the guard exists because of it. Scaling is unvalidated beyond this
  dataset.
- Extraction requires `ffmpeg`.
- Gemini 3 tool calling through an OpenAI-compatible endpoint fails with HTTP 400 (the adapter drops the required
  thought signatures), so agents must use the native `google_genai` provider; plain summaries over the
  OpenAI-compatible endpoint work. `gemini-3.8-flash` also rejects `thinkingLevel: minimal` — use `low`.

## Further reading

The final report, with the full method, design decisions and terminology, is in `final_reports/`, and the
results chapter corresponding to the tables above is `reports/results_chapter.tex`.
