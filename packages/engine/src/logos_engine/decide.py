"""``decide``: a typed choice among options that code lists, for steps that cannot rule by code.

Use it when a rule cannot decide and a human or a gate is not wanted (spec section 16). Code
lists the options and names the ``safe`` one. Providers, in order: TypeSafe (when the run has the
``typesafe`` integration), then one LLM call with the ``review`` role. When both fail the answer is
``safe`` with ``source="default"`` and confidence 0. ``decide`` never raises for a provider
failure (R1); only ``RunInterrupted`` (pause, cancel) propagates.

A provider's answer is kept in the step (``save_agent_state``). A rerun of the step after a
pause or an outage that asks the same questions on the same state gets it back with no call and
no charge (``attempts`` 0): a TypeSafe answer is not logged by ``run_call``. The ``safe`` default
is not kept, so a rerun asks the providers again.

``confidence`` of the LLM provider is the model's own statement, clipped to 0..1. It is NOT
calibrated: read it, but do not branch on it until the bench measures it.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict

from .agent import Finish, Trace, run_call
from .budget import BudgetExhausted, StageCapReached
from .context import RunInterrupted
from .provider import ProviderUnavailable
from .redact import scrub
from .spec import SpecError

if TYPE_CHECKING:
    from .context import RunContext

MAX_TYPESAFE_ATTEMPTS = 3
MAX_LLM_REPAIRS = 2
#: Charged to the ``review`` role for a TypeSafe call that reports no (or invalid) usage.
TYPESAFE_CEILING_TOKENS = 4096
_PROBLEM_CHARS = 200

Source = Literal["typesafe", "llm", "default"]


@dataclass(frozen=True)
class Question:
    """``options`` maps each option key to its meaning; ``safe`` is the key used when no
    provider answers."""

    instructions: str
    options: dict[str, str]
    safe: str

    def __post_init__(self) -> None:
        if not self.options or self.safe not in self.options:
            raise SpecError(f"question safe option {self.safe!r} is not one of its options")


@dataclass(frozen=True)
class Decision:
    choice: str
    probabilities: dict[str, float]
    confidence: float
    source: Source
    attempts: int = 0  # TypeSafe calls made for this decide() (the same on every question)


# -- providers --------------------------------------------------------------------------------


def _typesafe_client(api_key: str) -> Any:
    """A TypeSafe client for the run's key (the environment is never read). Imported lazily:
    the SDK is the optional ``typesafe`` extra. Tests replace this function."""
    from typesafe_sdk import RetryPolicy, TypeSafeClient

    return TypeSafeClient(api_key=api_key, retry=RetryPolicy(max_retries=0))


def _count(value: Any) -> bool:
    return type(value) is int and value >= 0


def _typesafe_answers(
    response: Any, questions: dict[str, Question]
) -> tuple[dict[str, Decision], list[str]]:
    found: dict[str, Decision] = {}
    problems: list[str] = []
    for key, question in questions.items():
        try:
            answer = response.choices[key]
            choice = answer.choice
            if choice not in question.options:
                problems.append(f"illegal choice {choice!r} for {key}")
                continue
            found[key] = Decision(
                choice,
                {str(k): float(v) for k, v in dict(answer.probabilities).items()},
                float(answer.confidence),
                "typesafe",
            )
        except (KeyError, AttributeError, TypeError, ValueError):
            problems.append(f"response missing or malformed question {key}")
    return found, problems


async def _typesafe(
    ctx: RunContext,
    name: str,
    state: dict[str, Any],
    questions: dict[str, Question],
    model: str | None,
    max_attempts: int,
    problems: list[str],
) -> tuple[dict[str, Decision] | None, int]:
    """(decisions or None, calls made). Every illegal or failed call is retried within the cap."""
    secret = ctx.integrations.get("typesafe")
    key = secret.get_secret_value() if secret is not None else ""
    if not key:
        return None, 0
    attempts = 0
    try:
        from typesafe_sdk import Choice

        client = _typesafe_client(key)
    except Exception as exc:  # noqa: BLE001 - a missing SDK or bad key falls through to the LLM
        problems.append(scrub(f"typesafe unavailable: {type(exc).__name__}: {exc}"))
        return None, 0
    kwargs: dict[str, Any] = {
        "state": state,
        "questions": {
            k: Choice(instructions=q.instructions, criteria=q.options) for k, q in questions.items()
        },
    }
    if model is not None:
        kwargs["model"] = model
    for _ in range(max(0, min(max_attempts, MAX_TYPESAFE_ATTEMPTS))):
        ctx.checkpoint()
        ctx.budget.ensure_open()
        attempts += 1
        try:
            response = await asyncio.to_thread(client.system_one, **kwargs)
        except RunInterrupted:
            raise
        except Exception as exc:  # noqa: BLE001 - a provider failure is retried, then falls through
            problems.append(scrub(f"typesafe call failed: {type(exc).__name__}: {exc}"))
            continue
        usage = getattr(response, "usage", None)
        counts = (getattr(usage, "input_tokens", None), getattr(usage, "output_tokens", None))
        if all(_count(n) for n in counts):
            ctx.usage.add("review", *counts)
        else:
            ctx.usage.add("review", 0, TYPESAFE_CEILING_TOKENS)
            ctx.emit(
                f"{ctx.engine_key}.decision.usage_assumed",
                {"decision": name, "tokens": TYPESAFE_CEILING_TOKENS},
                summary=f"TypeSafe reported no valid usage; {TYPESAFE_CEILING_TOKENS} tokens "
                "were charged.",
            )
        found, bad = _typesafe_answers(response, questions)
        if not bad:
            return found, attempts
        problems.extend(scrub(p) for p in bad)
    return None, attempts


def _llm_tool(questions: dict[str, Question]) -> dict[str, Any]:
    properties = {
        k: {
            "type": "object",
            "description": q.instructions,
            "properties": {
                "choice": {"type": "string", "enum": list(q.options)},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            },
            "required": ["choice", "confidence"],
            "additionalProperties": False,
        }
        for k, q in questions.items()
    }
    return {
        "type": "function",
        "function": {
            "name": "answer",
            "description": "Your choice for every question, with your confidence from 0 to 1.",
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
        },
    }


def _llm_answers(raw: Any, questions: dict[str, Question]) -> tuple[dict[str, Decision], list[str]]:
    found: dict[str, Decision] = {}
    problems: list[str] = []
    if not isinstance(raw, dict):
        return found, ["the answer must be a JSON object keyed by question"]
    for key, question in questions.items():
        entry = raw.get(key)
        choice = entry.get("choice") if isinstance(entry, dict) else None
        confidence = entry.get("confidence") if isinstance(entry, dict) else None
        if choice not in question.options:
            problems.append(f"{key}: choice must be one of {sorted(question.options)}")
        elif isinstance(confidence, bool) or not isinstance(confidence, int | float):
            problems.append(f"{key}: confidence must be a number from 0 to 1")
        else:
            found[key] = Decision(choice, {choice: 1.0}, min(1.0, max(0.0, confidence)), "llm")
    return found, problems


class _Answers(BaseModel):
    """The model's answers as sent; ``_llm_answers`` reads them."""

    model_config = ConfigDict(extra="allow")


async def _llm(
    ctx: RunContext,
    name: str,
    state: dict[str, Any],
    questions: dict[str, Question],
    problems: list[str],
) -> dict[str, Decision] | None:
    def validate(args: dict[str, Any], trace: Trace) -> tuple[_Answers | None, list[str]]:
        _, bad = _llm_answers(args, questions)
        return (None, [scrub(p) for p in bad]) if bad else (_Answers(**args), [])

    tool = _llm_tool(questions)["function"]
    try:
        # A logged call: a rerun of the step after a pause gets the same decision back.
        result = await run_call(
            ctx,
            f"decide-{name}",
            role="review",
            system="You decide for a research pipeline. Answer every question with exactly one "
            "of its option keys, using the answer tool, and state your confidence from 0 to 1.",
            task={
                "decision": name,
                "state": state,
                "questions": {
                    k: {"instructions": q.instructions, "options": q.options}
                    for k, q in questions.items()
                },
            },
            finish=Finish(_Answers, lambda out, trace: [], validate, tool["parameters"]),
            finish_name="answer",
            repairs=MAX_LLM_REPAIRS,
        )
    except (RunInterrupted, ProviderUnavailable, BudgetExhausted, StageCapReached):
        raise  # an outage or a spent budget stops the stage; it does not pick the safe option
    except Exception as exc:  # noqa: BLE001 - a broken client falls through to the safe option
        problems.append(scrub(f"llm decision failed: {type(exc).__name__}: {exc}"))
        return None
    for rejected in result.trace.rejections:
        problems.extend(rejected)
    if result.output is None:  # why no answer came: the reason of every stop
        problems.append(scrub(f"llm decision failed ({result.stopped}): {result.reason}"))
        return None
    found, _ = _llm_answers(result.output.model_dump(), questions)
    return found


# -- the primitive ----------------------------------------------------------------------------


def _sha256(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def _kept(ctx: RunContext, key: str | None, shas: dict[str, str]) -> dict[str, Decision] | None:
    """The decisions an earlier run of this step kept under ``key`` for the same state and
    options; None when there are none."""
    load = getattr(ctx, "load_step_state", None)
    saved = load(key) if key is not None and callable(load) else None
    if not saved or any(saved.get(k) != v for k, v in shas.items()):
        return None
    try:
        return {k: Decision(**{**d, "attempts": 0}) for k, d in saved["decisions"].items()}
    except (KeyError, TypeError, AttributeError):
        return None  # an unreadable file is asked again


async def decide(
    ctx: RunContext,
    name: str,
    state: dict[str, Any],
    questions: dict[str, Question],
    *,
    model: str | None = None,
    max_attempts: int = MAX_TYPESAFE_ATTEMPTS,
) -> dict[str, Decision]:
    """Answer every question. ``model`` names the TypeSafe model (default: the provider's own);
    ``max_attempts`` (at most 3) caps the TypeSafe calls, e.g. to a run's remaining allowance.
    Never raises for a provider failure: see the module doc."""
    shas = {
        "state_sha256": _sha256(state),
        "options_sha256": _sha256({k: q.options for k, q in questions.items()}),
    }
    claim = getattr(ctx, "claim_key", None)
    key = claim(f"decision-{name}") if callable(claim) else None
    kept = _kept(ctx, key, shas)
    if kept is not None and set(kept) == set(questions):
        return kept
    problems: list[str] = []
    decisions, attempts = await _typesafe(
        ctx, name, state, questions, model, max_attempts, problems
    )
    if decisions is None:
        decisions = await _llm(ctx, name, state, questions, problems)
    if decisions is None:
        decisions = {
            k: Decision(q.safe, {q.safe: 1.0}, 0.0, "default") for k, q in questions.items()
        }
    decisions = {
        k: Decision(d.choice, d.probabilities, d.confidence, d.source, attempts)
        for k, d in decisions.items()
    }
    if (
        key is not None
        and any(d.source != "default" for d in decisions.values())
        and callable(getattr(ctx, "save_agent_state", None))
    ):
        ctx.save_agent_state(
            key, {**shas, "decisions": {k: asdict(d) for k, d in decisions.items()}}
        )
    first = next(iter(decisions.values()), None)
    ctx.emit(
        f"{ctx.engine_key}.decision",
        {
            "name": name,
            "questions": list(questions),
            "choice": {k: d.choice for k, d in decisions.items()},
            "confidence": {k: d.confidence for k, d in decisions.items()},
            "source": first.source if first else "default",
            **shas,
            "problems": [p[:_PROBLEM_CHARS] for p in problems[-3:]],
        },
        summary=f"Decision {name}: " + ", ".join(f"{k}={d.choice}" for k, d in decisions.items()),
    )
    return decisions


def decide_blocking(ctx: RunContext, *args: Any, **kwargs: Any) -> dict[str, Decision]:
    """``decide`` for sync steps (run in a worker thread); never call it from async code."""
    return ctx._blocking(decide(ctx, *args, **kwargs))
