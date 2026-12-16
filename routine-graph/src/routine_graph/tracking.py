"""Resource accounting and MLflow setup shared by graph construction and evaluation runs.

Embeddings and summaries are remote API calls, so no local GPU is involved; `peak_rss_mb` and `cpu_seconds`
measure this process (plus any child processes) only.
"""

import threading
import time
from pathlib import Path

import psutil

from routine_graph.database.indexes import index_paths

# MLflow 3.18 put the './mlruns' file store into maintenance mode and refuses it; a local SQLite file is the
# supported local backend. Artifacts land in ./mlartifacts. Browse with:
#     mlflow ui --backend-store-uri sqlite:///mlflow.db
DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"


class ResourceMonitor:
    """Wall time, process CPU time and peak resident memory across a block of work."""

    def __init__(self, interval: float = 0.5):
        if interval <= 0:
            raise ValueError("Sampling interval must be positive")
        self.interval = interval
        self.process = psutil.Process()
        self.peak_rss = 0
        self.wall_seconds = 0.0
        self.cpu_seconds = 0.0
        self._stop = threading.Event()
        self._thread = None
        self._cpu_start = 0.0
        self._wall_start = 0.0

    def _total_rss(self) -> int:
        total = self.process.memory_info().rss
        for child in self.process.children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.Error:
                continue
        return total

    def _sample(self):
        while not self._stop.wait(self.interval):
            try:
                self.peak_rss = max(self.peak_rss, self._total_rss())
            except psutil.Error:
                return

    def __enter__(self):
        times = self.process.cpu_times()
        self.peak_rss = self._total_rss()
        self._cpu_start = times.user + times.system
        self._wall_start = time.monotonic()
        self._stop.clear()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        times = self.process.cpu_times()
        self.cpu_seconds = round(times.user + times.system - self._cpu_start, 2)
        self.wall_seconds = round(time.monotonic() - self._wall_start, 2)
        return False

    @property
    def metrics(self) -> dict:
        return {"wall_seconds": self.wall_seconds, "cpu_seconds": self.cpu_seconds,
                "peak_rss_mb": round(self.peak_rss / 1e6, 1)}


class CountingEmbedder:
    """Wraps an ActivityEmbedder to count what memory construction actually sent to the embedding API."""

    def __init__(self, embedder):
        self.embedder = embedder
        self.document_count = 0
        self.query_count = 0
        self.character_count = 0

    def embed_texts(self, texts):
        self.document_count += len(texts)
        self.character_count += sum(len(text) for text in texts)
        return self.embedder.embed_texts(texts)

    def embed_query(self, query):
        self.query_count += 1
        self.character_count += len(query)
        return self.embedder.embed_query(query)

    def embed(self, label, description):
        return self.embed_texts([self.embedder.activity_text(label, description)])[0]

    @property
    def metrics(self) -> dict:
        return {"embedding_documents": self.document_count, "embedding_queries": self.query_count,
                "embedding_characters": self.character_count}

    def __getattr__(self, name):
        return getattr(self.embedder, name)


def storage_sizes(db_path: str, index_path: str) -> dict:
    """Bytes on disk for one snapshot: the SQLite database and every FAISS index it owns."""
    database = Path(db_path)
    sizes = {"db_bytes": database.stat().st_size if database.is_file() else 0}
    total = sizes["db_bytes"]
    for channel, path in index_paths(index_path).items():
        size = path.stat().st_size if path.is_file() else 0
        sizes[f"index_{channel}_bytes"] = size
        total += size
    manifest = Path(str(index_path) + ".manifest.json")
    total += manifest.stat().st_size if manifest.is_file() else 0
    sizes["storage_total_bytes"] = total
    sizes["storage_total_mb"] = round(total / 1e6, 2)
    return sizes


def token_totals(usage_metadata: dict) -> dict:
    """Flatten a LangChain get_usage_metadata_callback mapping into input/output/cached token totals."""
    totals = {"input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0}
    for counts in usage_metadata.values():
        totals["input_tokens"] += counts.get("input_tokens", 0)
        totals["output_tokens"] += counts.get("output_tokens", 0)
        details = counts.get("input_token_details") or {}
        totals["cached_input_tokens"] += details.get("cache_read", 0)
    totals["total_tokens"] = totals["input_tokens"] + totals["output_tokens"]
    return totals


def configure_mlflow(experiment: str, tracking_uri: str | None = None):
    """Point MLflow at a local store and select the experiment. Returns the mlflow module."""
    import mlflow

    mlflow.set_tracking_uri(tracking_uri or DEFAULT_TRACKING_URI)
    mlflow.set_experiment(experiment)
    return mlflow
