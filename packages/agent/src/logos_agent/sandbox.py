"""The agent's sandbox: the SDK's ``SandboxAgent`` with its ``Shell`` capability, and the rule that
nothing of a row leaves it.

- ``Sandbox`` is what ``Runtime`` needs to run a turn as a ``SandboxAgent``: the SDK's
  ``SandboxRunConfig`` (client and options, such as Docker with the network off), the
  capabilities and the manifest (the files the sandbox starts with).
- ``shell`` is the SDK's ``Shell`` capability made one-shot (each ``exec_command`` runs to its end
  through ``session.exec``; no PTY, no ``write_stdin``), with ``shell_guardrail`` on its output.
  One call is one run, and on Docker for Windows the SDK's PTY path loses the output.
- ``shell_guardrail`` is a ``ToolOutputGuardrail``: what the command printed never reaches the
  model as it is. The last line that is a JSON object passes ``ExecDisclosure`` field by field
  (a field that breaks a rule is replaced, the others pass); anything else, or a failed check, is
  withheld; an error leaves only as its exit code and the name of its exception. A run has two
  statuses: how the code ran and what of its output may be shown. ``on_run`` gets every run and
  returns the id it was recorded under, which the model gets to cite.
"""

from __future__ import annotations

import contextvars
import hashlib
import inspect
import json
import logging
import re
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, nullcontext
from dataclasses import dataclass, replace
from typing import Any

from agents import ToolGuardrailFunctionOutput, ToolOutputGuardrail, ToolOutputGuardrailData
from agents.sandbox import Manifest, SandboxRunConfig
from agents.sandbox.capabilities import Capability, Shell, ShellToolSet
from agents.sandbox.capabilities.tools import ExecCommandTool
from agents.sandbox.entries import File
from pydantic import Field

from .disclosure import NO_JSON, WITHHELD_KEY, ExecDisclosure
from .events import with_why

logger = logging.getLogger(__name__)
SUCCEEDED = "succeeded"
WITHHELD = "withheld"
TIMEOUT = "timeout"
#: How long one command may run. A command runs to its end or is stopped (there is no session to
#: come back to), so this is a limit of the platform, not the model's wait for output.
COMMAND_SECONDS = 180
TIMEOUT_TEXT = f"the command did not end within {COMMAND_SECONDS} seconds"
TIMEOUT_ALTERNATIVE = "run a smaller piece of work per call"
#: The most characters of what a command printed that the model gets, its start and its end: every
#: later call of the session sends them again.
PRINTED_START, PRINTED_END = 15_000, 5_000
EXIT_CODE = "exit_code"
CHECK_FAILED = "check_failed"
_EXIT = re.compile(r"^Process exited with code (-?\d+)$", re.M)
_HEADER = "\nOutput:\n"
#: One to three lines printed four times or more in a row: a library's warning, once per worker.
_REPEATED = re.compile(r"((?:[^\n]*\n){1,3}?)(\1{3,})")
_EXCEPTION = re.compile(r"^([A-Za-z_][\w.]*(?:Error|Exception|Warning|Interrupt|Exit))\b", re.M)
_QUOTED = (re.compile(r"'([^'\n]{1,200})'"), re.compile(r'"([^"\n]{1,200})"'))


@dataclass(frozen=True)
class Sandbox:
    run_config: SandboxRunConfig
    capabilities: Sequence[Capability]
    manifest: Manifest | None = None


@dataclass(frozen=True)
class ShellRun:
    """One command and how it ended, as the guardrail saw it. ``execution_status`` is how the
    code ran (``succeeded`` or ``failed``, by its exit code); ``output_status`` is what of its
    output may be shown (``shown``, ``partial`` or ``withheld``): code that ran but printed what
    may not leave is ``succeeded`` and ``withheld``, never ``failed``. ``output`` passed the
    disclosure (a withheld field is a placeholder); the reason fields name the first rule
    broken, never a value."""

    command: str
    execution_status: str  # succeeded, failed
    output_status: str  # shown, partial, withheld
    exit_code: int | None
    output: dict[str, Any] | None
    reason_code: str | None = None
    reason: str | None = None
    safe_alternative: str | None = None
    withheld_fields: int = 0
    rules: tuple[str, ...] = ()  # every rule broken, in order, once each
    call_id: str | None = None  # the tool call that ran it, when the SDK gives one


OnRun = Callable[[ShellRun], Awaitable[str | None] | str | None]


#: Where the run of the call being made keeps its streams (set by ``_Once`` for one call).
_STREAMS: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "streams", default=None
)


def streams_of(stdout: bytes, stderr: bytes, exit_code: int | None) -> dict[str, Any]:
    """How a run ended, its two streams apart: each by its sha256 and size, never its text (what
    a command printed may hold rows; only what passed the disclosure is recorded)."""

    def held(data: bytes) -> dict[str, Any]:
        return {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}

    return {"stdout": held(stdout), "stderr": held(stderr), "exit_code": exit_code}


class _OneShot:
    """The session as ``ExecCommandTool`` sees it: no PTY, so every command runs to its end. The
    SDK joins stdout and stderr into one text: ``exec`` keeps them apart for the call's record."""

    def __init__(self, session: Any) -> None:
        self._session = session

    def supports_pty(self) -> bool:
        return False

    async def exec(self, *args: Any, **kwargs: Any) -> Any:
        result = await self._session.exec(*args, **kwargs)
        kept = _STREAMS.get()
        if kept is not None:
            kept.update(streams_of(result.stdout, result.stderr, result.exit_code))
        return result

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)


def _strings_of(command: str) -> frozenset[str]:
    """The quoted literals of the command: the model may see its own words echoed."""
    return frozenset(found for pattern in _QUOTED for found in pattern.findall(command))


def _last_json(text: str) -> Any:
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except ValueError:
                continue
    return None


def _readable(printed: str) -> str:
    """What a command printed, the lines it repeats given once with their count, and of a text
    still too long its start and its end, saying how much is left out."""

    def once(found: re.Match[str]) -> str:
        lines, again = found.group(1), len(found.group(2)) // len(found.group(1))
        return f"{lines}[the same again, {again} times]\n"

    text = _REPEATED.sub(once, printed)
    left_out = len(text) - PRINTED_START - PRINTED_END
    if left_out <= 0:
        return text
    return (
        f"{text[:PRINTED_START]}\n[{left_out} characters left out: print a summary instead]\n"
        f"{text[-PRINTED_END:]}"
    )


def judge(text: Any, command: str, disclosure: ExecDisclosure, words: frozenset[str]) -> ShellRun:
    """How a command ended and what of its output may be shown, from ``exec_command``'s text."""
    text = text if isinstance(text, str) else str(text)
    found = _EXIT.search(text)
    exit_code = int(found.group(1)) if found else None
    printed = text.split(_HEADER, 1)[1] if _HEADER in text else ""
    if exit_code is None:
        return ShellRun(command, "failed", WITHHELD, None, None, TIMEOUT, TIMEOUT_TEXT,
                        TIMEOUT_ALTERNATIVE)  # fmt: skip
    if exit_code != 0:
        errors = _EXCEPTION.findall(printed)
        name = errors[-1].rsplit(".", 1)[-1] if errors else None
        reason = f"exit code {exit_code}" + (f", {name}" if name else "")
        if disclosure.open:  # the model may see the data: it reads its own traceback
            return ShellRun(command, "failed", "shown", exit_code, {"text": _readable(printed)},
                            EXIT_CODE, reason)  # fmt: skip
        return ShellRun(command, "failed", WITHHELD, exit_code, None, EXIT_CODE, reason)
    payload = _last_json(printed)
    if disclosure.open and payload is None:
        return ShellRun(command, SUCCEEDED, "shown", 0, {"text": _readable(printed)})
    codes: list[str]
    if payload is None:
        shown, codes = None, [NO_JSON]
    else:
        shown, codes = disclosure.sift(payload, allowed=words | _strings_of(command))
    if not codes:
        return ShellRun(command, SUCCEEDED, "shown", 0, shown)
    rules = tuple(dict.fromkeys(codes))
    first = disclosure.rules[rules[0]]
    kept = shown is not None and any(
        not (isinstance(v, dict) and set(v) == {WITHHELD_KEY}) for v in shown.values()
    )
    return ShellRun(
        command,
        SUCCEEDED,
        "partial" if kept else WITHHELD,
        0,
        shown if kept else None,
        first.code,
        first.reason,
        first.safe_alternative,
        len(codes),
        rules,
    )


def _command(data: ToolOutputGuardrailData) -> str:
    try:
        arguments = json.loads(data.context.tool_arguments or "{}")
    except ValueError:
        return ""
    return str(arguments.get("cmd") or "") if isinstance(arguments, dict) else ""


def feedback(run: ShellRun, run_id: str | None, disclosure: ExecDisclosure) -> dict[str, Any]:
    """What the model gets of a run: its id, both statuses, what may be shown, and for a field
    or a run held back the rule (code, reason, a safe way to print it); never a value."""
    message: dict[str, Any] = {
        "run_id": run_id,
        "execution_status": run.execution_status,
        "output_status": run.output_status,
    }
    if run.exit_code is not None:
        message["exit_code"] = run.exit_code
    if run.output is not None:
        message["output"] = run.output
    if run.reason_code:
        message["reason_code"] = run.reason_code
    if run.reason:
        message["reason"] = run.reason
    if run.safe_alternative:
        message["safe_alternative"] = run.safe_alternative
    if run.withheld_fields:
        message["withheld_fields"] = run.withheld_fields
    others = [disclosure.rules[c] for c in run.rules[1:]]
    if others:
        message["other_rules"] = [
            {"reason_code": r.code, "reason": r.reason, "safe_alternative": r.safe_alternative}
            for r in others
        ]
    return message


def call_key(arguments: str | None, state: Any = None, before: str | None = None) -> str:
    """The hash of a call: its command and the state the sandbox is in (``why`` is not part of
    it: the same command asked for another reason is the same call). A command that holds its own
    code is told by its text; one that runs a file, also by the command that ran ``before`` it:
    the file may have changed since."""
    command = _parsed_arguments(arguments).get("cmd")
    own_code = any(mark in str(command) for mark in ("<<", " -c "))
    return digest_of([command, state, *([] if own_code else [before])])


def _parsed_arguments(arguments: str | None) -> dict[str, Any]:
    try:
        given = json.loads(arguments or "{}")
    except ValueError:
        return {}
    return given if isinstance(given, dict) else {}


def digest_of(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def shell_guardrail(
    disclosure: ExecDisclosure,
    on_run: OnRun,
    words: Callable[[], Iterable[str]] = frozenset,
    state: Callable[[], Any] = lambda: None,
    known: Mapping[str, dict[str, Any]] | None = None,
) -> ToolOutputGuardrail[Any]:
    """The guardrail on ``exec_command``: the model gets ``feedback`` (the run's id, its two
    statuses, the disclosed output and the rules a held field broke); never what the command
    printed."""

    ran: dict[str, dict[str, Any]] = dict(known or {})  # call hash -> what the model was sent
    asked: dict[str, str] = {}  # call id -> its hash

    async def disclose(data: ToolOutputGuardrailData) -> ToolGuardrailFunctionOutput:
        command = _command(data)
        arguments = data.context.tool_arguments
        call = getattr(data.context, "tool_call_id", None)
        # the key the call had when it was made: another one may have ended since
        key = asked.pop(str(call), None) or call_key(arguments, state(), guardrail.before)  # type: ignore[attr-defined]
        if key in ran:  # the same call again: the first answer, the sandbox did not run it
            note = {**ran[key], "note": "already ran: this is the result of the same call"}
            return ToolGuardrailFunctionOutput.reject_content(
                json.dumps(note, ensure_ascii=False),
                output_info={"execution_status": "repeated", "output_status": "repeated"},
            )
        try:
            run = judge(data.output, command, disclosure, frozenset(words()))
        except Exception as exc:  # a check that failed shows nothing
            run = ShellRun(command, SUCCEEDED, WITHHELD, None, None, CHECK_FAILED,
                           f"the output could not be checked ({type(exc).__name__})")  # fmt: skip
        if (call_id := getattr(data.context, "tool_call_id", None)) is not None:
            run = replace(run, call_id=str(call_id))
        recorded = on_run(run)
        run_id = await recorded if inspect.isawaitable(recorded) else recorded
        sent = feedback(run, run_id, disclosure)
        guardrail.before = digest_of(command)  # type: ignore[attr-defined]
        if run.execution_status == SUCCEEDED:
            ran[key] = sent
            ran[call_key(arguments, state(), guardrail.before)] = sent  # type: ignore[attr-defined]
        text = json.dumps(sent, ensure_ascii=False)
        info = {"execution_status": run.execution_status, "output_status": run.output_status}
        return ToolGuardrailFunctionOutput.reject_content(text, output_info=info)

    guardrail = ToolOutputGuardrail(guardrail_function=disclose, name="cell_disclosure")
    guardrail.ran = ran  # type: ignore[attr-defined]
    guardrail.state = state  # type: ignore[attr-defined]
    guardrail.asked = asked  # type: ignore[attr-defined]
    guardrail.before = ""  # type: ignore[attr-defined]  # the last command that ran
    return guardrail


class _Once(ExecCommandTool):
    """``exec_command`` that does not run a call whose answer the guardrail already has. Every
    command gets ``COMMAND_SECONDS``: the SDK's wait for output is the time limit of a one-shot
    run, and the model does not choose it. ``streams``: each call that ran (by its call id), its
    stdout and stderr apart and its exit code (``streams_of``), until the record takes it."""

    guardrail: Any = None
    around: Callable[[], AbstractAsyncContextManager[None]] = nullcontext
    streams: dict[str, dict[str, Any]] | None = None

    async def _invoke(self, ctx: object, raw_input: str) -> str:
        async with self.around():
            return await self._command(ctx, raw_input)

    async def _command(self, ctx: object, raw_input: str) -> str:
        key = call_key(raw_input, self.guardrail.state(), self.guardrail.before)
        self.guardrail.asked[str(getattr(ctx, "tool_call_id", None))] = key
        if key in self.guardrail.ran:
            return ""  # the guardrail answers with the first result
        try:
            asked = json.loads(raw_input)
        except ValueError:
            return await super()._invoke(ctx, raw_input)  # the SDK says what is wrong with it
        if isinstance(asked, dict):
            asked["yield_time_ms"] = COMMAND_SECONDS * 1000
            raw_input = json.dumps(asked)
        kept: dict[str, Any] = {}
        token = _STREAMS.set(kept)
        try:
            return await super()._invoke(ctx, raw_input)
        finally:
            _STREAMS.reset(token)
            call_id = getattr(ctx, "tool_call_id", None)
            if kept and call_id is not None:
                if self.streams is None:
                    self.streams = {}
                self.streams[str(call_id)] = kept


class _GuardedShell(Shell):
    guardrail: Any = Field(default=None, exclude=True)
    on_bind: Any = Field(default=None, exclude=True)

    def bind(self, session: Any) -> None:
        super().bind(session)
        if self.on_bind is not None:
            self.on_bind(session)


async def renew(found: tuple[Any, Any], session: Any, files: Mapping[str, bytes]) -> None:
    """``session`` goes on in a fresh container of the client and options ``found`` that holds only
    ``files``: nothing written in the old one is left. The object stays the one the run, its tools
    and ``LiveSandboxes`` hold, so what is inside it is exchanged."""
    client, options = found
    manifest = session.state.manifest.model_copy(
        update={"entries": {name: File(content=data) for name, data in files.items()}}
    )
    fresh = await client.create(manifest=manifest, options=options)
    try:
        await fresh.start()
    except BaseException:
        await client.delete(fresh)
        raise
    session._inner, fresh._inner = fresh._inner, session._inner
    try:
        await client.delete(fresh)
    except Exception as exc:  # out of the agent's reach already
        logger.warning("old sandbox not deleted: %s", type(exc).__name__)


def shell(
    guardrail: ToolOutputGuardrail[Any],
    on_bind: Callable[[Any], None] | None = None,
    description: str | None = None,
    needs_approval: Callable[..., Any] | bool = False,
    around: Callable[[], AbstractAsyncContextManager[None]] = nullcontext,
) -> Shell:
    """The SDK's ``Shell`` capability, one-shot, with ``guardrail`` on its output and ``why`` among
    its arguments. ``on_bind`` gets the live session (for tools that write files into it);
    ``description`` replaces the SDK's (the disclosure policy goes there). ``needs_approval`` is
    the SDK's: the runtime's budget check goes here. ``around`` is entered for each command:
    it makes the session ready before the command and holds it so until the command ends."""

    def configure(toolset: ShellToolSet) -> None:
        old = toolset.exec_command
        tool = _Once(
            session=_OneShot(old.session),
            user=old.user,
            workspace_scope=toolset.workspace_scope,
            needs_approval=needs_approval,
        )
        tool.guardrail = guardrail
        tool.around = around
        schema = dict(tool.params_json_schema)
        schema["properties"] = {
            k: v for k, v in schema.get("properties", {}).items() if k != "yield_time_ms"
        }
        tool.params_json_schema = with_why(schema)
        if description:
            tool.description = description
        tool.tool_output_guardrails = [guardrail]
        toolset.exec_command = tool
        toolset.write_stdin = None

    made = _GuardedShell(configure_tools=configure)
    made.guardrail = guardrail
    made.on_bind = on_bind
    return made
