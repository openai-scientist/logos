"""Shared stage helpers: failures, JSON requests with bounded repair, small formatters."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, TypeVar

from logos_engine import Finish, ProviderMalformed, ProviderRejected, Trace
from pydantic import BaseModel

from logos_hypothesis.llm.models import LLMPort, LLMResponseError
from logos_hypothesis.llm.parsing import extract_json_object
from logos_hypothesis.pipeline.contracts import Findings
from logos_hypothesis.pipeline.models import StageContext
from logos_hypothesis.prompts.loader import RenderedPrompt

logger = logging.getLogger(__name__)

Validator = Callable[[dict[str, Any]], Findings]
T = TypeVar("T")

_NO_CAP = 10**9  # the call's own token cap never binds; the stage budget does


class StageFailure(Exception):
    """A stage cannot produce a valid result; the run stops with this code."""

    def __init__(self, code: str, message: str, warnings: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.warnings = warnings


def compact_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def bullet_list(items: tuple[str, ...] | list[str], empty: str = "none") -> str:
    return "; ".join(items) if items else empty


class JsonAnswer(BaseModel):
    """The accepted answer of :func:`request_json`, as the call log keeps it."""

    data: dict[str, Any]
    warnings: list[str] = []


async def request_json(
    ctx: StageContext,
    prompt: RenderedPrompt,
    *,
    label: str,
    validate: Validator | None = None,
    llm: LLMPort | None = None,
    max_tokens: int | None = None,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Ask for one JSON object; on a parse or contract failure ask the model to repair it.

    The call goes through ``logos_engine.run_call``: it is logged in the step, a rerun of the
    step replays it, and the stage budget bounds it. Returns ``(data, warnings)``; soft problems
    left on the last attempt are returned as warnings. At most ``stage_max_retries`` repair
    rounds are made; the final failure raises :class:`StageFailure` ``LLM_OUTPUT_INVALID``
    (nothing is fabricated). Provider errors propagate to the runner's bounded stage retry.
    """
    if ctx.call is None:
        raise RuntimeError("this stage context has no model call host")
    client = llm or ctx.llm
    repairs = max(0, ctx.settings.stage_max_retries)

    def judge(data: dict[str, Any], trace: Trace) -> tuple[JsonAnswer | None, list[str]]:
        findings = validate(data) if validate else Findings()
        if findings.ok:
            return JsonAnswer(data=data, warnings=list(findings.warnings)), []
        if not findings.errors and len(trace.rejections) == repairs:
            # Only soft problems remain on the last attempt: accept the data, keep them visible.
            warnings = [*findings.warnings, *findings.soft]
            return JsonAnswer(data=data, warnings=warnings), []
        return None, [*findings.errors, *findings.soft]

    options: dict[str, Any] = {
        "response_format": {"type": "json_object"} if prompt.json_mode else None
    }
    if (tokens := max_tokens or prompt.max_tokens) is not None:
        options["max_tokens"] = tokens
    if prompt.temperature is not None:
        options["temperature"] = prompt.temperature
    result = await ctx.call(
        label,
        role="review" if client is ctx.reviewer else "stage",
        system=prompt.system,
        task=prompt.user,
        finish=Finish(
            JsonAnswer,
            check=lambda _answer, _trace: [],
            validate=judge,
            from_text=extract_json_object,
        ),
        repairs=repairs,
        max_tokens=_NO_CAP,
        llm=client,
        call_options=options,
    )
    if result.output is not None:
        return result.output.data, tuple(result.output.warnings)
    error = result.error
    if isinstance(error, ProviderRejected | ProviderMalformed):
        raise LLMResponseError(f"{getattr(client, 'model', label)}: {error}") from error
    if error is not None:
        raise error
    logger.warning("%s: invalid model output: %s", label, result.problems)
    raise StageFailure(
        "LLM_OUTPUT_INVALID",
        f"{label}: the model did not return a valid answer after "
        f"{max(1, len(result.trace.rejections))} attempt(s): " + "; ".join(result.problems[:6]),
    )


async def gather_limited(factories: Sequence[Callable[[], Awaitable[T]]], limit: int) -> list[T]:
    """Run coroutine factories with bounded concurrency, results in input order.

    The first exception cancels the remaining work and is re-raised unchanged.
    """
    semaphore = asyncio.Semaphore(max(1, limit))

    async def run(factory: Callable[[], Awaitable[T]]) -> T:
        async with semaphore:
            return await factory()

    tasks = [asyncio.ensure_future(run(f)) for f in factories]
    try:
        return list(await asyncio.gather(*tasks))
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
