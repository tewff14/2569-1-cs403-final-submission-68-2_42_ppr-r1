"""Interactive terminal chat with the query agent.

Each question is answered by a fresh agent run over the graph, exactly as `routine-graph ask` does. Follow-up
questions work because the last few exchanges are passed along as context; the agent still has to retrieve
evidence for every answer, so earlier answers are never treated as facts on their own.
"""

from collections.abc import Callable
import sys
import textwrap
from typing import TextIO

HELP = """Commands:
  /participant ID   switch participant (or /p ID)
  /people           list participants in the graph
  /trace            show or hide the agent's tool calls
  /evidence         list the nodes behind the last answer
  /clear            forget earlier questions in this conversation
  /help             show this help
  /quit             leave (also Ctrl+D or Ctrl+C)
Anything else is a question for the agent."""

HISTORY_TURNS = 3


def with_history(question: str, history: list[tuple[str, str]]) -> str:
    """The question, prefixed by recent exchanges so that follow-ups such as 'and after that?' resolve."""
    if not history:
        return question
    earlier = "\n".join(f"Q: {q}\nA: {a}" for q, a in history[-HISTORY_TURNS:])
    return (f"Earlier in this conversation (context only; retrieve evidence again before relying on it):\n"
            f"{earlier}\n\nCurrent question: {question}")


def format_trace(tool_calls: list[dict]) -> str:
    lines = []
    for call in tool_calls:
        arguments = ", ".join(f"{k}={v!r}" for k, v in call["arguments"].items())
        returned = ", ".join(call["returned"][:6]) + (" ..." if len(call["returned"]) > 6 else "")
        lines.append(f"  {call['step']:>2}. {call['tool']}({arguments}) -> {returned or 'nothing'}")
    return "\n".join(lines)


def format_evidence(evidence: list[dict]) -> str:
    if not evidence:
        return "  (no nodes were retrieved)"
    return "\n".join(f"  [{e['reference']}]{' ' + e['day'] if 'day' in e else ''} {e['label']}" for e in evidence)


def run_chat(ask: Callable[[str, str], dict], participants: list[str], participant: str | None = None,
             *, read: Callable[[str], str] = input, out: TextIO = sys.stdout, trace: bool = False) -> None:
    """Read-answer loop. ask(question, participant) returns the agent's result dictionary."""
    def say(text: str = "") -> None:
        print(text, file=out, flush=True)

    if not participants:
        say("The graph has no activities. Run `routine-graph ingest` first.")
        return
    if participant is None:
        participant = participants[0]
    elif participant not in participants:
        say(f"No participant {participant}; choose one of: {', '.join(participants)}")
        return

    say("Routine Graph chat. Ask about habits, routines and activities; /help for commands.")
    say(f"Participants: {', '.join(participants)}")
    say(f"Talking about: {participant}")
    history: list[tuple[str, str]] = []
    last: dict | None = None
    while True:
        try:
            line = read(f"\n[{participant}] you> ").strip()
        except (EOFError, KeyboardInterrupt):
            say()
            break
        if not line:
            continue
        if line.startswith("/"):
            command, _, argument = line.partition(" ")
            argument = argument.strip()
            if command in ("/quit", "/exit", "/q"):
                break
            if command == "/help":
                say(HELP)
            elif command == "/people":
                say(", ".join(participants))
            elif command in ("/participant", "/p"):
                if argument not in participants:
                    say(f"Choose one of: {', '.join(participants)}")
                else:
                    participant, history, last = argument, [], None
                    say(f"Talking about: {participant} (conversation cleared)")
            elif command == "/trace":
                trace = not trace
                say(f"Tool-call trace {'on' if trace else 'off'}.")
            elif command == "/evidence":
                say(format_evidence(last["evidence"]) if last else "Ask a question first.")
            elif command == "/clear":
                history, last = [], None
                say("Conversation cleared.")
            else:
                say(f"Unknown command {command}. /help lists them.")
            continue

        say("agent> thinking ...")
        try:
            result = ask(with_history(line, history), participant)
        except KeyboardInterrupt:
            say("(interrupted)")
            continue
        except Exception as error:  # Keep the session alive on API or retrieval errors.
            say(f"agent> error: {type(error).__name__}: {error}")
            continue
        last = result
        if trace and result.get("tool_calls"):
            say(format_trace(result["tool_calls"]))
        answer = result["answer"].strip()
        say("agent> " + textwrap.indent(answer, "       ").lstrip())
        calls = len(result.get("tool_calls", []))
        say(f"       ({calls} tool call{'s' if calls != 1 else ''}, {len(result['evidence'])} nodes read; "
            f"/evidence to list them)")
        history.append((line, answer))
    say("Bye.")
