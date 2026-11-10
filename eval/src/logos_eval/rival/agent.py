"""A coding agent as the opponent of the full pipeline in the bench.

The loop follows mini-swe-agent (SWE-agent): one linear message history, one action per reply
taken from a fenced block of the reply (no provider tool-calling interface), every action run by
its own subprocess, limits checked before each model call, a cap on consecutive malformed replies,
and an exit that is a state of the loop. It differs in what it must prove: the agent gives a final
answer, code reruns the saved script it names, and a number the rerun does not print fails the
answer.

The arm gets the same table, problem text, model, temperature (all in the model the caller
passes) and literature search as the pipeline. The system prompt is the frozen file
``fixtures/rival/system.md``; its sha256 is in the output. A model, a key or a literature search
that is missing is the caller's error: nothing here makes up an answer.

Limits: ``max_tokens`` (input and output of every reply, as the gateway reports them) and
``max_seconds`` of wall clock. A limit ends the run on the last verified final answer, or on no
answer. When the agent gives a final answer with budget left, up to three fixed nudges ask it to
check its work and to try another specification; the agent may answer again after each.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import shutil
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from logos_eval.prompt_arm import Model, Reply
from logos_eval.rival import answer as answers
from logos_eval.rival.literature import Literature, lookup, normalised
from logos_eval.rival.workspace import DATA_FILE, Workspace, WorkspaceError, clip

PROMPT_PATH = Path(__file__).resolve().parents[3] / "fixtures" / "rival" / "system.md"
DEFAULT_TOKENS = 2_300_000
DEFAULT_MINUTES = 34.0
#: The seconds one script may run, at most; the time left in the run caps it further.
SCRIPT_SECONDS = 300.0
MAX_FORMAT_ERRORS = 5
#: Fixed, in order. A fourth nudge never exists.
NUDGES = (
    "Check your own work. Reread the data handling and the model in your script, look for a "
    "mistake that would change the estimate, and run what you need. If you find a mistake, fix "
    "it and give a new final answer; if not, give your final answer again.",
    "Try another specification that a careful analyst could defend (another set of controls, "
    "another functional form or another model family). Say what it gives. Then give your "
    "final answer: keep the planned specification unless you find it was wrong.",
    "Last check. Is the claim, the direction and the size of your answer supported by what "
    "the scripts printed, and are the data problems in your conclusion? Give your final answer.",
)

_BLOCK = re.compile(r"```([A-Za-z]*)[ \t]*\r?\n(.*?)```", re.DOTALL)


class RivalError(RuntimeError):
    """The rival cannot run: no model, a missing prompt or table, an unusable table."""


@dataclass(frozen=True)
class Limits:
    max_tokens: int = DEFAULT_TOKENS
    max_seconds: float = DEFAULT_MINUTES * 60
    script_seconds: float = SCRIPT_SECONDS
    nudges: int = len(NUDGES)

    def __post_init__(self) -> None:
        if self.max_tokens <= 0 or self.max_seconds <= 0 or self.script_seconds <= 0:
            raise ValueError("limits must be positive")
        if not 0 <= self.nudges <= len(NUDGES):
            raise ValueError(f"nudges must be between 0 and {len(NUDGES)}")


@dataclass
class Outcome:
    answer: dict[str, Any]
    stop: str
    tokens: int
    seconds: float
    turns: int
    nudges: int
    scripts: list[str]
    rerun: dict[str, Any] | None
    prompt_sha256: str
    messages: list[dict[str, str]] = field(repr=False, default_factory=list)


def prompt_sha256(path: Path = PROMPT_PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _prompt(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise RivalError(f"the rival prompt {path} cannot be read: {exc}") from exc


def _opening(problem: str, table: Path) -> str:
    try:
        frame = pd.read_csv(table, nrows=2000)
        rows = sum(1 for _ in table.open("rb")) - 1
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        raise RivalError(f"the table {table} cannot be read as a CSV: {exc}") from exc
    columns = "\n".join(f"- {name} ({dtype})" for name, dtype in frame.dtypes.items())
    return (
        f"Research problem:\n{problem}\n\nThe table is `{DATA_FILE}` in your workspace: "
        f"{rows} rows and {len(frame.columns)} columns.\n{columns}"
    )


def _action(reply: str) -> tuple[str, str] | str:
    """(kind, body) of the one fenced block, or a message that says what is wrong."""
    blocks = [(lang.lower(), body) for lang, body in _BLOCK.findall(reply)]
    if len(blocks) != 1:
        return "Send exactly one fenced block per reply: a `python` block or an `action` block."
    kind, body = blocks[0]
    if kind not in {"python", "action"}:
        return "The block language must be `python` or `action`."
    return kind, body


def _json(body: str) -> dict[str, Any] | str:
    try:
        value = json.loads(body)
    except ValueError as exc:
        return f"The action block is not valid JSON: {exc}"
    if not isinstance(value, dict) or not isinstance(value.get("tool"), str):
        return 'The action must be a JSON object with a "tool" name.'
    return value


@dataclass
class _State:
    messages: list[dict[str, str]]
    tokens: int = 0
    turns: int = 0
    nudges: int = 0
    format_errors: int = 0
    candidate: dict[str, Any] | None = None
    rerun: dict[str, Any] | None = None
    last_failure: str = ""
    stop: str = ""


async def run_rival(
    *,
    model: Model | None,
    table: Path,
    problem: str,
    workspace: Path,
    literature: Literature | None,
    blocked_dois: Sequence[str] = (),
    limits: Limits | None = None,
    python: str | None = None,
    clock: Callable[[], float] = time.monotonic,
    prompt_path: Path = PROMPT_PATH,
) -> Outcome:
    """Run the agent on one table and return its verified answer. The caller saves the outcome
    with ``save_outcome``."""
    limits = limits or Limits()
    if model is None:
        raise RivalError("the rival needs a model: none was given")
    if literature is None:
        raise RivalError("the rival needs the literature search Logos uses: none was given")
    raw_prompt = _prompt(prompt_path)
    system = raw_prompt.decode("utf-8")
    digest = hashlib.sha256(raw_prompt).hexdigest()
    opening = _opening(problem, table)
    kwargs = {"python": python} if python else {}
    space = Workspace(workspace, **kwargs)
    shutil.copyfile(table, space.root / DATA_FILE)
    blocked = normalised(blocked_dois)
    start = clock()
    state = _State(
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": opening},
        ]
    )

    def left() -> str:
        spent = clock() - start
        return (
            f"[{max(limits.max_tokens - state.tokens, 0)} tokens and "
            f"{max(limits.max_seconds - spent, 0):.0f} seconds left]"
        )

    while True:
        if state.tokens >= limits.max_tokens:
            state.stop = "budget"
        elif clock() - start >= limits.max_seconds:
            state.stop = "time"
        if state.stop:
            break
        remaining = limits.max_seconds - (clock() - start)
        try:
            reply = await asyncio.wait_for(model(state.messages), timeout=remaining)
        except TimeoutError:
            state.stop = "time"
            break
        state.turns += 1
        state.tokens += reply.tokens
        state.messages.append({"role": "assistant", "content": reply.text})
        observation = await _step(state, reply, space, literature, blocked, limits, start, clock)
        if state.stop:
            break
        state.messages.append({"role": "user", "content": f"{observation}\n{left()}"})

    answer = (
        state.candidate
        if state.candidate is not None
        else answers.empty_answer(state.last_failure or f"no final answer ({state.stop})")
    )
    return Outcome(
        answer=answer,
        stop=state.stop,
        tokens=state.tokens,
        seconds=clock() - start,
        turns=state.turns,
        nudges=state.nudges,
        scripts=sorted(p.relative_to(space.root).as_posix() for p in space.root.glob("scripts/*")),
        rerun=state.rerun,
        prompt_sha256=digest,
        messages=state.messages,
    )


async def _step(
    state: _State,
    reply: Reply,
    space: Workspace,
    literature: Literature,
    blocked: frozenset[str],
    limits: Limits,
    start: float,
    clock: Callable[[], float],
) -> str:
    """Do the action of one reply; return the observation. Sets ``state.stop`` to end the run."""
    parsed = _action(reply.text)
    if isinstance(parsed, str):
        if state.candidate is not None and "```" not in reply.text:
            return _done(state, limits, start, clock)  # a plain reply: the agent is done
        return _format_error(state, parsed)
    kind, body = parsed
    seconds = max(min(limits.script_seconds, limits.max_seconds - (clock() - start)), 1.0)
    try:
        if kind == "python":
            state.format_errors = 0
            return _run(space, space.save_script(body), seconds)
        action = _json(body)
        if isinstance(action, str):
            return _format_error(state, action)
        state.format_errors = 0
        return await _tool(state, action, space, literature, blocked, limits, start, clock, seconds)
    except WorkspaceError as exc:
        return f"Error: {exc}"
    except Exception as exc:  # a failing source or tool goes back to the agent as an observation
        return f"Error: {type(exc).__name__}: {exc}"


def _format_error(state: _State, message: str) -> str:
    state.format_errors += 1
    if state.format_errors >= MAX_FORMAT_ERRORS:
        state.stop = "format_errors"
    return message


def _run(space: Workspace, script: str, seconds: float) -> str:
    result = space.run(script, timeout=seconds)
    head = f"Saved as {script}."
    if result.timed_out:
        return f"{head} It was stopped after {seconds:.0f} seconds.\n{clip(result.stdout)}"
    err = f"\nstderr:\n{clip(result.stderr)}" if result.stderr.strip() else ""
    return f"{head} Exit code {result.exit_code}.\nstdout:\n{clip(result.stdout)}{err}"


async def _tool(
    state: _State,
    action: dict[str, Any],
    space: Workspace,
    literature: Literature,
    blocked: frozenset[str],
    limits: Limits,
    start: float,
    clock: Callable[[], float],
    seconds: float,
) -> str:
    tool = action["tool"]
    if tool == "read_file":
        return space.read(str(action.get("path", "")))
    if tool == "write_file":
        space.write(str(action.get("path", "")), str(action.get("content", "")))
        return "Written."
    if tool == "literature":
        queries = [str(q) for q in action.get("queries", []) if str(q).strip()]
        if not queries:
            return 'Give "queries": a list of search strings.'
        limit = min(max(int(action.get("limit", 5)), 1), 10)
        return await lookup(literature, queries, limit, blocked)
    if tool == "final":
        return _final(state, action, space, limits, start, clock, seconds)
    return f"Unknown tool {tool!r}. Tools: read_file, write_file, literature, final."


def _final(
    state: _State,
    action: dict[str, Any],
    space: Workspace,
    limits: Limits,
    start: float,
    clock: Callable[[], float],
    seconds: float,
) -> str:
    """Check a final answer: its shape, then a rerun of its script. A number the rerun does not
    print fails it, and the agent is told which."""
    try:
        answer = answers.build_answer(action)
    except ValueError as exc:
        state.last_failure = f"the last final answer was refused: {exc}"
        return f"Final answer refused: {exc}"
    if answer["status"] == "tested":
        try:
            result = space.run(answer["source"], timeout=seconds)
        except WorkspaceError as exc:
            state.last_failure = f"the last final answer was refused: {exc}"
            return f"Final answer refused: {exc}"
        absent = (
            answers.missing_numbers(answer, result.stdout)
            if result.ok
            else list(answers.NUMBER_FIELDS)
        )
        state.rerun = {
            "script": answer["source"],
            "exit_code": result.exit_code,
            "timed_out": result.timed_out,
            "absent": absent,
        }
        if absent:
            why = "the rerun did not finish" if not result.ok else "the rerun did not print"
            state.last_failure = f"{why}: {', '.join(absent)}"
            return (
                f"Final answer failed: {why} {', '.join(absent)} of {answer['source']}. Print "
                "every reported number in the script and give the final answer again."
            )
    state.candidate = answer
    state.last_failure = ""
    return _done(state, limits, start, clock)


def _done(state: _State, limits: Limits, start: float, clock: Callable[[], float]) -> str:
    """The agent holds a verified answer and says it is done: nudge, or end."""
    out_of_room = state.tokens >= limits.max_tokens or clock() - start >= limits.max_seconds
    if state.nudges >= limits.nudges or out_of_room:
        state.stop = "done"
        return ""
    nudge = NUDGES[state.nudges]
    state.nudges += 1
    return f"Your final answer is recorded. {nudge}"


def save_outcome(outcome: Outcome, out: Path, limits: Limits) -> None:
    """``answer.json`` (the common shape) and ``run.json`` (everything else) in ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "answer.json").write_text(json.dumps(outcome.answer, indent=2), encoding="utf-8")
    run = {k: v for k, v in asdict(outcome).items() if k not in {"answer", "messages"}}
    run["prompt_path"] = PROMPT_PATH.name
    run["limits"] = asdict(limits)
    run["nudge_texts"] = list(NUDGES[: outcome.nudges])
    (out / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    (out / "transcript.json").write_text(json.dumps(outcome.messages, indent=2), encoding="utf-8")
