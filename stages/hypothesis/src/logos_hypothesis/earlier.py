"""What the researcher's earlier runs on this file asked and found, and the answers they gave this
stage before.

The Platform tells the stage, for each earlier run of the same owner on the same data whose
results were unsealed, every claim it tested and what it found (``Inputs.earlier_results``), and
how many runs of other owners looked (a count only, ``prior_unseals``). Code keeps them in the
object ``earlier_results``, which the agent reads through one view; the agent decides whether to
replicate a claim, sharpen it or ask a new question. The researcher sees, before
approving the set, which claims repeat an earlier one with what it found, and that a new claim
chosen after those results were seen is a second look at the same rows.

An answer the researcher gave this stage before (the claim they stated or skipped, the gaps they
chose) comes back in the project views (``earlier_answers``). When this run asks the same thing
about the same research question on the same file, code takes it as the answer, says so where the
set is approved, and asks again only when the researcher says to change it."""

from __future__ import annotations

from typing import Any

from logos_contract.artifacts import EarlierAnswer
from logos_engine.context import RunContext
from logos_engine.harness import (
    Actor,
    Workspace,
    earlier_answers_of,
    keep_answer,
    same_question,
    where_answered,
)

#: The workspace object of the earlier runs: ``results`` (one per claim), ``own_runs`` (ids) and
#: ``other_owner_runs`` (at least this many runs of other owners looked at the same data).
EARLIER = "earlier_results"
#: The earlier answers code used in place of a question: ``{topic: {word, where, run_id}}``.
CARRIED = "carried_answers"
CLAIM_TOPIC = "claim"
GAPS_TOPIC = "gaps"
#: The words that say what a claim chosen after the earlier results is worth.
SEEN_WORDS = (
    "A claim chosen after these results were seen is tested on rows that were already looked "
    "at: the design stage labels it exploratory, never confirmatory, whether it repeats an "
    "earlier claim or is new. A fresh confirmatory test needs new data."
)
#: The assessments that withhold a claim: the claim states nothing, whatever the verdict was.
WITHHELD = frozenset({"invalid", "inconclusive"})
_SHORT = 8
_LINE = 260
#: The most earlier tests of one pair of columns the hypothesis task lists.
_HISTORY = 6


def prelude_earlier(ctx: RunContext, ws: Workspace) -> None:
    """Keep what the Platform sent about the earlier runs; nothing on a first run."""
    inputs = getattr(getattr(ctx, "request", None), "inputs", None)
    if inputs is None:
        return
    results = [r.model_dump(mode="json") for r in inputs.earlier_results]
    own = sorted(
        {run_id for p in inputs.prior_unseals for run_id in p.run_ids}
        | {r["run_id"] for r in results}
    )
    others = max((p.other_owner_count for p in inputs.prior_unseals), default=0)
    if results or own or others:
        ws.put(
            EARLIER,
            {"results": results, "own_runs": own, "other_owner_runs": others},
            Actor.code,
        )


def results_of(ws: Workspace) -> list[dict[str, Any]]:
    return list((ws.get(EARLIER) or {}).get("results") or [])


def _number(value: Any) -> str:
    return f"{value:.3g}" if isinstance(value, int | float) else "?"


def found_words(result: dict[str, Any]) -> str:
    """What one earlier claim found, in words, from the stored fields only."""
    if result.get("verdict") is None:
        return "no report of that run holds a result"
    covariates = result.get("covariates")
    # an earlier result recorded before the design was carried says nothing of its adjustment
    design = (
        "its adjustment is not recorded"
        if covariates is None
        else f"adjusted for {', '.join(covariates)}"
        if covariates
        else "unadjusted"
    )
    estimate = ""
    if result.get("estimate") is not None:
        estimate = f"{result.get('metric') or 'estimate'} {_number(result['estimate'])}"
        if result.get("ci_low") is not None and result.get("ci_high") is not None:
            estimate += f" [{_number(result['ci_low'])}, {_number(result['ci_high'])}]"
        estimate += f" ({design})"
    if result.get("assessment") in WITHHELD:
        codes = ", ".join(result.get("assessment_codes") or [])
        said = (
            f"its claim was withheld as {result['assessment']}"
            + (f" ({codes})" if codes else "")
            + (f": {result['assessment_reason']}" if result.get("assessment_reason") else "")
            + f"; the test's verdict {result['verdict']} is not evidence for or against the claim"
        )
        if estimate:
            said += f"; the number it computed, not a finding: {estimate}"
    else:
        said = f"{result['verdict']}"
        if result.get("assessment") and result["assessment"] != result["verdict"]:
            said += f" (assessed {result['assessment']})"
        if estimate:
            said += f", {estimate}"
    if result.get("next_step"):
        said += f"; next step it named: {str(result['next_step']).replace('_', ' ')}"
    return said


def rows_words(ws: Workspace) -> str:
    """Whether this run's confirmation rows are the rows the earlier results were computed on."""
    same = {r.get("same_rows") for r in results_of(ws)}
    if True in same:
        return (
            "This run's split is the split of those runs: the split is drawn from the file, so "
            "the same file gives the same confirmation rows, and they were already looked at."
        )
    if same == {False}:
        return (
            "This run's split is not the split of those runs, but it is drawn from the same "
            "rows, so most of its confirmation rows were already looked at."
        )
    return "Whether this run's confirmation rows are those rows is not known."


def agent_view(ws: Workspace, value: Any) -> Any:
    """The earlier runs as the agent reads them: each claim with what it found in words, how many
    runs looked, whether the rows are the same, and what a claim chosen now is worth."""
    if not value:
        return value
    return {
        "results": [
            {
                **{
                    k: r.get(k)
                    for k in (
                        "run_id",
                        "hypothesis_id",
                        "exposure",
                        "outcome",
                        "population",
                        "statement",
                        "headline",
                        "assessment",
                        "assessment_codes",
                        "covariates",
                        "next_step",
                        "next_step_note",
                    )
                },
                "found": found_words(r),
            }
            for r in value.get("results") or []
        ],
        "your_earlier_runs": len(value.get("own_runs") or []),
        "other_owners_runs_at_least": value.get("other_owner_runs") or 0,
        "rows": rows_words(ws),
        "what_a_claim_chosen_now_is_worth": SEEN_WORDS,
    }


def _columns(values: list[str] | None) -> frozenset[str]:
    return frozenset(str(v) for v in values or [])


def repeats(ws: Workspace, hypothesis: dict[str, Any]) -> list[dict[str, Any]]:
    """The earlier claims on the same exposure and outcome columns as ``hypothesis``."""
    variables = hypothesis.get("variables") or {}
    exposure, outcome = _columns(variables.get("exposure")), _columns(variables.get("outcome"))
    return [
        r
        for r in results_of(ws)
        if exposure
        and outcome
        and _columns(r.get("exposure")) == exposure
        and _columns(r.get("outcome")) == outcome
    ]


def evidence_draft(ws: Workspace) -> str:
    """For the agent about to propose hypotheses: every earlier claim on each pair of columns and
    what it found, oldest first (the newest ``_HISTORY``), so a prediction is weighed against the
    whole record, not its last line, before it is written; empty on a first run."""
    by_pair: dict[tuple[frozenset[str], frozenset[str]], list[dict[str, Any]]] = {}
    for r in results_of(ws):
        by_pair.setdefault((_columns(r.get("exposure")), _columns(r.get("outcome"))), []).append(r)
    if not by_pair:
        return ""
    lines = []
    for (exposure, outcome), found in by_pair.items():
        lines.append(
            f"- {', '.join(sorted(exposure))} -> {', '.join(sorted(outcome))}: {len(found)} "
            f"earlier test{'s' if len(found) != 1 else ''}"
            + (f", the newest {_HISTORY}:" if len(found) > _HISTORY else ":")
        )
        lines += [
            "  "
            + _clip(
                f"run {r['run_id'][:_SHORT]} found {found_words(r)}; its claim: "
                f'"{r.get("statement") or "?"}"'
            )
            for r in found[-_HISTORY:]
        ]
    return "\n".join(
        [
            "Code proposes no hypothesis. What your earlier runs on this file found:",
            *lines,
            "Weigh it before you predict a direction: a claim the evidence points against needs "
            "its reason in the hypothesis. " + SEEN_WORDS,
        ]
    )


def _clip(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _LINE else text[: _LINE - 3].rstrip() + "..."


def selection_lines(ws: Workspace, hypotheses: list[dict[str, Any]]) -> list[str]:
    """For the researcher who approves the set: each selected claim that repeats an earlier one
    with what that one found, each new one as chosen after those results; empty on a first run."""
    if not results_of(ws):
        return []
    lines = []
    for h in hypotheses:
        found = repeats(ws, h)
        if found:
            earlier = found[-1]
            lines.append(
                _clip(
                    f"- {h['id']} repeats a claim of your run {earlier['run_id'][:_SHORT]} "
                    f"({len(found)} earlier test{'s' if len(found) != 1 else ''} of these "
                    f"columns): it found {found_words(earlier)}."
                )
            )
        else:
            lines.append(f"- {h['id']} is a new claim, chosen after those results were seen.")
    return [
        "Your earlier runs on this file and what they found:",
        *lines,
        rows_words(ws),
        "So every claim chosen now, repeated or new, is a second look at those rows: the design "
        "stage labels it exploratory.",
    ]


# -- the researcher's earlier answers -------------------------------------------------------------


def research_question(ws: Workspace) -> str:
    """The research question of the run: the topic of the job, which an answer is tied to."""
    return str((ws.get("question") or {}).get("topic") or "")


def earlier_answer(ctx: RunContext, ws: Workspace, topic: str) -> EarlierAnswer | None:
    """The researcher's newest earlier answer of ``topic`` on this file to the same research
    question; None on a first run or when the question differs."""
    asked = research_question(ws)
    if not asked:
        return None
    found = earlier_answers_of(ctx, topic).get(topic)
    return found if found is not None and same_question(found.question, asked) else None


def ref(answer: EarlierAnswer) -> str:
    """The id of the researcher's earlier answer a record stands on when code carries it."""
    return f"earlier:{answer.run_id}:{answer.record_id}"


def carried_ref(ws: Workspace, topic: str) -> str:
    """``ref`` of the earlier answer code noted as used for ``topic``; empty when none was."""
    held = (ws.get(CARRIED) or {}).get(topic) or {}
    return f"earlier:{held['run_id']}:{held['record_id']}" if held else ""


def keep(ctx: RunContext, ws: Workspace, topic: str, word: str) -> None:
    """Tell the Platform the researcher's answer, so a later run on this file can use it."""
    if asked := research_question(ws):
        keep_answer(ctx, topic, topic, word, asked)


def note_carried(ctx: RunContext, ws: Workspace, topic: str, answer: EarlierAnswer, said: str):
    """Record that code used ``answer`` as the researcher's answer of ``topic``; ``said`` is the
    answer in words."""
    with ws.exclusive():
        held = dict(ws.get(CARRIED) or {})
        held[topic] = {
            "word": said,
            "where": where_answered(ctx, answer),
            "run_id": answer.run_id,
            "record_id": answer.record_id,
        }
        ws.put(CARRIED, held, Actor.code)


def carried_of(ws: Workspace) -> dict[str, dict[str, Any]]:
    return dict(ws.get(CARRIED) or {})


def drop_carried(ws: Workspace, topic: str) -> None:
    with ws.exclusive():
        held = carried_of(ws)
        if topic in held:
            ws.put(CARRIED, {k: v for k, v in held.items() if k != topic}, Actor.code)


_TOPIC_WORDS = {CLAIM_TOPIC: "your claim", GAPS_TOPIC: "the gaps to work on"}


def carried_lines(ws: Workspace) -> list[str]:
    """One line per earlier answer the set uses, for the researcher who approves it."""
    held = carried_of(ws)
    if not held:
        return []
    return [
        "Your earlier answers this set uses (you were not asked again):",
        *(
            _clip(
                f"- {_TOPIC_WORDS.get(topic, topic)}: {entry['word']}, your answer "
                f"{entry['where']} to the same question"
            )
            for topic, entry in sorted(held.items())
        ),
        "To change one, reject and say which: the question is put to you again.",
    ]
