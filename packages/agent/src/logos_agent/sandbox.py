"""The agent's sandbox: the SDK's ``SandboxAgent`` with its ``Shell`` capability, and the rule that
nothing of a row leaves it.

- ``Sandbox`` is what ``Runtime`` needs to run a turn as a ``SandboxAgent``: the SDK's
  ``SandboxRunConfig`` (client and options, such as Docker with the network off), the
  capabilities and the manifest (the files the sandbox starts with).
- ``shell`` is the SDK's ``Shell`` capability made one-shot (each ``exec_command`` runs to its end
  through ``session.exec``; no PTY, no ``write_stdin``), with ``shell_guardrail`` on its output.
  One call is one run, and on Docker for Windows the SDK's PTY path loses the output.
- ``shell_guardrail`` is a ``ToolOutputGuardrail``: what the command printed never reaches the
  model as it is. The last line that is a JSON object passes ``Disclosure`` (cells and summary
  statistics); anything else, or a failed check, is withheld; an error leaves only as its exit
  code and the name of its exception. ``on_run`` gets every run (command, status, exit code, the
  disclosed output) and returns the id it was recorded under, which the model gets to cite.
"""

from __future__ import annotations

import inspect
import json
import re
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from agents import ToolGuardrailFunctionOutput, ToolOutputGuardrail, ToolOutputGuardrailData
from agents.sandbox import Manifest, SandboxRunConfig
from agents.sandbox.capabilities import Capability, Shell, ShellToolSet
from agents.sandbox.capabilities.tools import ExecCommandTool
from pydantic import Field

from .ports import Disclosure, Withheld

SHELL_TOOL = "exec_command"
PRINT_JSON = (
    "print one JSON object on the last line: cells ({'n': rows, ...statistics}) and summary "
    "statistics under their names, never rows or raw values"
)
_EXIT = re.compile(r"^Process exited with code (-?\d+)$", re.M)
_HEADER = "\nOutput:\n"
_EXCEPTION = re.compile(r"^([A-Za-z_][\w.]*(?:Error|Exception|Warning|Interrupt|Exit))\b", re.M)
_QUOTED = (re.compile(r"'([^'\n]{1,200})'"), re.compile(r'"([^"\n]{1,200})"'))


@dataclass(frozen=True)
class Sandbox:
    run_config: SandboxRunConfig
    capabilities: Sequence[Capability]
    manifest: Manifest | None = None


@dataclass(frozen=True)
class ShellRun:
    """One command and how it ended, as the guardrail saw it: ``output`` passed ``Disclosure``."""

    command: str
    status: str  # ok, failed, withheld, timeout
    exit_code: int | None
    output: dict[str, Any] | None
    reason: str | None = None


OnRun = Callable[[ShellRun], Awaitable[str | None] | str | None]


class _OneShot:
    """The session as ``ExecCommandTool`` sees it: no PTY, so every command runs to its end."""

    def __init__(self, session: Any) -> None:
        self._session = session

    def supports_pty(self) -> bool:
        return False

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


def judge(text: Any, command: str, disclosure: Disclosure, words: frozenset[str]) -> ShellRun:
    """How a command ended and what of its output may be shown, from ``exec_command``'s text."""
    text = text if isinstance(text, str) else str(text)
    found = _EXIT.search(text)
    exit_code = int(found.group(1)) if found else None
    printed = text.split(_HEADER, 1)[1] if _HEADER in text else ""
    if exit_code is None:
        return ShellRun(command, "timeout", None, None, "the command did not end in time")
    if exit_code != 0:
        errors = _EXCEPTION.findall(printed)
        name = errors[-1].rsplit(".", 1)[-1] if errors else None
        reason = f"exit code {exit_code}" + (f", {name}" if name else "")
        return ShellRun(command, "failed", exit_code, None, reason)
    payload = _last_json(printed)
    if payload is None:
        return ShellRun(command, "withheld", 0, None, f"no JSON object: {PRINT_JSON}")
    try:
        shown = disclosure.check(payload, allowed=words | _strings_of(command))
    except Withheld as withheld:
        return ShellRun(command, "withheld", 0, None, withheld.reason)
    return ShellRun(command, "ok", 0, shown)


def _command(data: ToolOutputGuardrailData) -> str:
    try:
        arguments = json.loads(data.context.tool_arguments or "{}")
    except ValueError:
        return ""
    return str(arguments.get("cmd") or "") if isinstance(arguments, dict) else ""


def shell_guardrail(
    disclosure: Disclosure,
    on_run: OnRun,
    words: Callable[[], Iterable[str]] = frozenset,
) -> ToolOutputGuardrail[Any]:
    """The guardrail on ``exec_command``: the model gets the run's id, its status and the
    disclosed output, or why it was withheld; never what the command printed."""

    async def disclose(data: ToolOutputGuardrailData) -> ToolGuardrailFunctionOutput:
        command = _command(data)
        try:
            run = judge(data.output, command, disclosure, frozenset(words()))
        except Exception as exc:  # a check that failed shows nothing
            run = ShellRun(command, "withheld", None, None, type(exc).__name__)
        recorded = on_run(run)
        run_id = await recorded if inspect.isawaitable(recorded) else recorded
        message: dict[str, Any] = {"run_id": run_id, "status": run.status}
        if run.exit_code is not None:
            message["exit_code"] = run.exit_code
        if run.output is not None:
            message["output"] = run.output
        if run.reason:
            message["reason"] = run.reason
        text = json.dumps(message, ensure_ascii=False)
        return ToolGuardrailFunctionOutput.reject_content(text, output_info={"status": run.status})

    return ToolOutputGuardrail(guardrail_function=disclose, name="cell_disclosure")


class _GuardedShell(Shell):
    guardrail: Any = Field(default=None, exclude=True)
    on_bind: Any = Field(default=None, exclude=True)

    def bind(self, session: Any) -> None:
        super().bind(session)
        if self.on_bind is not None:
            self.on_bind(session)


def shell(
    guardrail: ToolOutputGuardrail[Any], on_bind: Callable[[Any], None] | None = None
) -> Shell:
    """The SDK's ``Shell`` capability, one-shot, with ``guardrail`` on its output. ``on_bind``
    gets the live session (for tools that write files into it)."""

    def configure(toolset: ShellToolSet) -> None:
        old = toolset.exec_command
        tool = ExecCommandTool(
            session=_OneShot(old.session), user=old.user, workspace_scope=toolset.workspace_scope
        )
        tool.tool_output_guardrails = [guardrail]
        toolset.exec_command = tool
        toolset.write_stdin = None

    made = _GuardedShell(configure_tools=configure)
    made.guardrail = guardrail
    made.on_bind = on_bind
    return made
