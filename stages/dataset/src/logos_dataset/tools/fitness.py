"""The researcher's acceptance of the fitness verdict. Code computes the verdict, its reasons and
the rules that fired; nobody needs to accept it for the fitness item to be met. A not_fit verdict
goes to the researcher through this call, and any other verdict is accepted in the question at the
end of the stage. An acceptance is only ever the researcher's."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import Level
from logos_contract.artifacts import (
    InfoTier,
    Signal,
    SignalKind,
    SignalRefs,
    SignalSeverity,
)
from logos_contract.handoff import Fitness
from logos_contract.words import VERDICT_WORDS
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import (
    Actor,
    HarnessTool,
    Workspace,
    add_signal,
    answer_ref,
    answered_by,
    current_workspace,
    withdraw_signals,
)
from logos_engine.harness.tool_rules import ToolRule, accepted, describe, observation, violations
from pydantic import BaseModel

from logos_dataset.derived import verdict
from logos_dataset.population import population_facts
from logos_dataset.workspace import outcome_column, population_counts, put, question_rows

ACCEPT_FITNESS = "dataset.accept_fitness"
_NOT_YOURS = (
    "code computed this verdict and its item is met; the researcher accepts it in the question at "
    "the end of the stage, so there is nothing for you to accept"
)


class AcceptArgs(BaseModel):
    """The verdict comes from code: accepting it takes no argument."""


def _hint(args: Any) -> Level | None:
    computed = verdict(current_workspace())
    return Level.must_ask if computed is not None and computed[0] is Fitness.not_fit else None


def _stored(computed: tuple[Fitness, list[str], list[str]], by: str) -> dict[str, Any]:
    kind, reasons, rules = computed
    return {
        "verdict": kind.value,
        "reasons": reasons,
        "rules": rules,
        "accepted": True,
        "accepted_by": by,
    }


_SUMMARY = (
    "Bring a not_fit verdict that code computed to the researcher, who accepts or refuses it. Do "
    "not call it for any other verdict: you cannot accept one, and the researcher accepts it in "
    "the question at the end of the stage."
)
_EXAMPLE = "accept_fitness()"


def _computed(ws: Workspace) -> str | None:
    if verdict(ws) is not None:
        return None
    return "the verdict needs the question map, the split and the source attributes first"


def _not_yours(ws: Workspace) -> str | None:
    computed = verdict(ws)
    if (
        computed is not None
        and computed[0] is not Fitness.not_fit
        and answered_by() != "researcher"
    ):
        return _NOT_YOURS
    return None


RULES = (
    ToolRule(
        "A verdict exists: it needs the question map, the split and the source attributes.",
        _computed,
        "map the question and state the source attributes first",
    ),
    ToolRule(
        "Only a not_fit verdict is brought to the researcher; any other verdict is accepted by "
        "the researcher at the end of the stage.",
        _not_yours,
        "do nothing: the researcher accepts this verdict in the question at the end of the stage",
    ),
)


def _accept_fitness(ctx: RunContext, args: AcceptArgs) -> dict[str, Any]:
    ws = current_workspace()
    if found := violations(RULES, ws):
        return observation(found)
    computed = verdict(ws)
    assert computed is not None
    kind, reasons, rules = computed
    put(ws, "fitness", _stored(computed, answered_by()))
    signal_not_fit(ws)
    return accepted(verdict=kind.value, reasons=reasons, rules=rules)


#: The rows of the question map that name the exposure and the outcome the question shows.
ROLE_KINDS = ("exposure", "outcome")


def role_row(row: dict[str, Any]) -> bool:
    """An exposure or outcome row that a column covers exactly or by derivation: the rows whose
    unconfirmed state the verdict names."""
    return row["kind"] in ROLE_KINDS and row.get("coverage") in ("exact", "derived")


def accepted_at_the_end(ws: Workspace) -> None:
    """The researcher accepted the stage at its last question: that confirms each population the
    question showed with its counts and the exposure and outcome it named, and accepts the verdict
    computed now, and only that one, since a later change of it no longer matches what is stored."""
    rows = question_rows(ws)
    confirmed = [
        {**r, "coverage_by": "researcher"} if population_counts(ws, r) or role_row(r) else r
        for r in rows
    ]
    if confirmed != rows:
        put(ws, "question_map", confirmed, Actor.user, answer_ref=answer_ref())
    computed = verdict(ws)
    if computed is not None:
        put(ws, "fitness", _stored(computed, "researcher"), Actor.user, answer_ref=answer_ref())


def verdict_lines(ws: Workspace) -> list[str]:
    """What the question at the end of the stage shows of the verdict. It shows nothing before there
    is one: there is nothing to answer for. The limits of the question come first."""
    computed = verdict(ws)
    if computed is None:
        return []
    kind, reasons, _ = computed
    head = (
        f"The verdict on whether the data fits your question is: {VERDICT_WORDS[kind]}. "
        "Accepting the stage accepts this verdict and these limits:"
    )
    return [head, *[f"- {reason}" for reason in reasons]]


def end_of_stage_lines(ws: Workspace) -> list[str]:
    """The verdict and its limits, with the counts of who the question is about right after the
    head: those are what a question cut to its length should still show."""
    head, *limits = verdict_lines(ws) or [""]
    if not head:
        return []
    reading = ws.get("question_reading") or {}
    question = reading.get("question")
    original = (ws.get("intent") or {}).get("objective")
    lines = []
    if question and question != original:
        lines = [f"Working question for this table (agent's reading): {question}"]
        if reason := reading.get("reason"):
            lines.append(f"Why this reading: {reason}")
    return [*lines, head, *[f"- {fact}" for fact in population_facts(ws)], *limits]


def raise_fitness_signal(ws: Workspace, engine_key: str, reasons: list[str]) -> None:
    outcome = outcome_column(ws)
    add_signal(
        ws,
        Signal(
            kind=SignalKind.dataset_fitness,
            layer="L2",
            severity=SignalSeverity.blocking,
            stage=engine_key,
            refs=SignalRefs(object="fitness", columns=[outcome] if outcome else []),
            info_tier=InfoTier.i0,
            detail="; ".join(reasons),
        ),
    )


def signal_not_fit(ws: Workspace) -> None:
    """Keep the ``dataset_fitness`` signal in step with the verdict code computes now: there when
    it is not_fit, whether or not it was accepted, and gone when it changed. With no verdict yet
    nothing changes: the snapshot then names the missing inputs."""
    computed = verdict(ws)
    if computed is None:
        return
    withdraw_signals(ws, SignalKind.dataset_fitness, ws.ctx.engine_key)
    if computed[0] is Fitness.not_fit:
        raise_fitness_signal(ws, ws.ctx.engine_key, computed[1])


def fitness_tools() -> list[HarnessTool]:
    tool = Tool(
        "accept_fitness",
        describe(_SUMMARY, RULES, [_EXAMPLE]),
        AcceptArgs,
        _accept_fitness,
        mutates=True,
    )
    return [HarnessTool(tool, ACCEPT_FITNESS, hint=_hint)]
