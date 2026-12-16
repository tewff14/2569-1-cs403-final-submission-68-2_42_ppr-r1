import io
import unittest

from routine_graph.chat import run_chat, with_history


class ScriptedAgent:
    def __init__(self):
        self.calls = []

    def ask(self, question, participant):
        self.calls.append((question, participant))
        if "fail" in question:
            raise RuntimeError("endpoint down")
        return {"answer": f"answer {len(self.calls)}",
                "evidence": [{"reference": "habit:0", "participant": participant, "label": "coffee"},
                             {"reference": "activity:3", "participant": participant, "label": "coffee", "day": "DAY2"}],
                "tool_calls": [{"step": 1, "tool": "search_habits", "arguments": {"query": "coffee", "limit": 5},
                                "returned": ["habit:0"]}]}


def chat(lines, participants=("A1", "B2"), **kwargs):
    agent, out, feed = ScriptedAgent(), io.StringIO(), iter(lines)

    def read(_prompt):
        try:
            return next(feed)
        except StopIteration:
            raise EOFError from None

    run_chat(agent.ask, list(participants), read=read, out=out, **kwargs)
    return agent, out.getvalue()


class ChatTests(unittest.TestCase):
    def test_follow_up_carries_context_and_switching_participant_clears_it(self):
        agent, text = chat(["What do I drink?", "And after that?", "/p B2", "Where do I walk?", "/quit"])
        self.assertEqual(agent.calls[0], ("What do I drink?", "A1"))
        self.assertIn("Q: What do I drink?\nA: answer 1", agent.calls[1][0])
        self.assertTrue(agent.calls[1][0].endswith("Current question: And after that?"))
        self.assertEqual(agent.calls[2], ("Where do I walk?", "B2"))
        self.assertIn("agent> answer 3", text)
        self.assertIn("Bye.", text)

    def test_trace_evidence_and_errors_keep_the_session_alive(self):
        agent, text = chat(["/trace", "please fail", "coffee?", "/evidence", "/nonsense"])
        self.assertIn("error: RuntimeError: endpoint down", text)
        self.assertIn("1. search_habits(query='coffee', limit=5) -> habit:0", text)
        self.assertIn("[activity:3] DAY2 coffee", text)
        self.assertIn("Unknown command /nonsense", text)
        self.assertEqual(len(agent.calls), 2)

    def test_unknown_participant_and_empty_graph_stop_early(self):
        agent, text = chat(["hi"], participant="Z9")
        self.assertIn("No participant Z9", text)
        agent, text = chat(["hi"], participants=())
        self.assertIn("Run `routine-graph ingest` first", text)
        self.assertEqual(agent.calls, [])

    def test_history_is_bounded(self):
        history = [(f"q{i}", f"a{i}") for i in range(10)]
        prompt = with_history("now?", history)
        self.assertNotIn("q6", prompt)
        self.assertIn("q7", prompt)
        self.assertEqual(with_history("now?", []), "now?")


if __name__ == "__main__":
    unittest.main()
