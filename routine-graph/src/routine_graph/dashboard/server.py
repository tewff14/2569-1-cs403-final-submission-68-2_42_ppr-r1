"""Standard-library HTTP server for the dashboard; no extra dependencies."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlparse

from dotenv import load_dotenv

from routine_graph.agent.query_agent import QueryAgent
from routine_graph.database.sqlite_controller import Database
from routine_graph.retrieval import Retriever

STATIC = Path(__file__).parent / "static"


def build_graph(db: Database, participant: str) -> dict:
    """Routine -> habit -> activity graph for one participant.

    A routine links to a habit when one of its step activities is an occurrence of that habit;
    step activities that belong to no habit link to the routine directly.
    """
    events = {e["event_id"]: e for e in db.records("activity", participant=participant)}
    habits = db.records("habit", participant=participant)
    routines = db.records("routine", participant=participant)
    sequences = {s[0]: json.loads(s[5]) for s in db.get_sequences() if s[1] == participant}
    habit_of = {event_id: h["habit_id"] for h in habits for event_id in h["event_ids"]}

    nodes, edges = [], []
    for e in events.values():
        nodes.append({"id": f"activity:{e['event_id']}", "level": "activity", "label": e["label"], "day": e["day"],
                      "start_time": e["start_time"], "end_time": e["end_time"]})
    for h in habits:
        nodes.append({"id": f"habit:{h['habit_id']}", "level": "habit", "label": h["label"],
                      "observation_count": h["observation_count"], "day_count": h["day_count"]})
        edges += [{"source": f"habit:{h['habit_id']}", "target": f"activity:{i}", "relation": "occurrence"}
                  for i in h["event_ids"] if i in events]
    for r in routines:
        nodes.append({"id": f"routine:{r['routine_id']}", "level": "routine", "label": r["label"],
                      "observation_count": r["observation_count"], "day_count": r["day_count"]})
        habit_weight, direct = {}, set()
        for sequence_id in r["sequence_ids"]:
            for event_id in sequences.get(sequence_id, []):
                if event_id in habit_of:
                    habit_weight[habit_of[event_id]] = habit_weight.get(habit_of[event_id], 0) + 1
                elif event_id in events:
                    direct.add(event_id)
        edges += [{"source": f"routine:{r['routine_id']}", "target": f"habit:{h}", "relation": "contains", "weight": w}
                  for h, w in sorted(habit_weight.items())]
        edges += [{"source": f"routine:{r['routine_id']}", "target": f"activity:{i}", "relation": "step"}
                  for i in sorted(direct)]
    return {"participant": participant, "nodes": nodes, "edges": edges}


def make_handler(retriever: Retriever, chat_model: str, chat_provider: str, max_steps: int):
    db = retriever.db
    agent_lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, content_type: str):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, payload, status: int = 200):
            self._send(status, json.dumps(payload).encode(), "application/json")

        def _guard(self, action):
            try:
                self._json(action())
            except ValueError as error:
                self._json({"error": str(error)}, 400)
            except Exception as error:  # surface agent/provider failures to the page instead of a dropped socket
                self._json({"error": f"{type(error).__name__}: {error}"}, 500)

        def do_GET(self):
            url = urlparse(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path in ("/", "/index.html"):
                self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/participants":
                self._guard(lambda: sorted({row[1] for row in db.get_events()}))
            elif url.path == "/api/graph":
                self._guard(lambda: build_graph(db, query["participant"]))
            elif url.path == "/api/node":
                def node():
                    channel, node_id = query["id"].split(":")
                    found = db.get_node(channel, int(node_id))
                    if found is None:
                        raise ValueError(f"No node {query['id']}")
                    return found
                self._guard(node)
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            if urlparse(self.path).path != "/api/ask":
                return self._json({"error": "not found"}, 404)
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")

            def ask():
                with agent_lock:
                    agent = QueryAgent(retriever, chat_model, chat_provider, max_steps=max_steps)
                    return agent.ask(body.get("question", ""), body.get("participant") or None)
            self._guard(ask)

        def log_message(self, format, *args):
            pass

    return Handler


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Serve the Routine Graph dashboard")
    parser.add_argument("--db", default="data/routine_graph.db")
    parser.add_argument("--index", default="data/events.faiss", help="Activity index path; profile index paths are derived")
    parser.add_argument("--chat-model", default=os.getenv("ROUTINE_CHAT_MODEL", "google/gemini-3.6-flash"))
    parser.add_argument("--chat-provider", default=os.getenv("ROUTINE_CHAT_PROVIDER", "openrouter"))
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    if not Path(args.db).is_file():
        parser.error(f"Database does not exist: {args.db}")
    db = Database(args.db)
    retriever = Retriever(db, args.index)
    server = ThreadingHTTPServer((args.host, args.port),
                                 make_handler(retriever, args.chat_model, args.chat_provider, args.max_steps))
    print(f"Routine Graph dashboard on http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        retriever.close()
        db.close()


if __name__ == "__main__":
    main()
