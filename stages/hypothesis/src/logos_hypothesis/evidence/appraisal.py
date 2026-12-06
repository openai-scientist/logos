"""Rapid appraisal: a model judges the design, the risk of bias and the population match of each
card, in batches. The label says it is a rapid appraisal, not a full risk-of-bias assessment."""

from __future__ import annotations

import asyncio
from typing import Any

from logos_engine import BudgetExhausted, Finish, StageCapReached, run_call
from logos_engine.harness import (
    Actor,
    CheckResult,
    Workspace,
    current_workspace,
)
from logos_engine.narrate import add as add_sentences
from logos_engine.narrate import narrate
from pydantic import BaseModel, ConfigDict, Field

from logos_hypothesis.evidence.reading import reading_options
from logos_hypothesis.framing import RULE, frame_quotes, nonce_for
from logos_hypothesis.names import ENGINE_KEY

from .models import REVIEW_LIMIT, Appraisal, Card, Design, Protocol

#: The activity event of the appraisal's progress: one each time a batch of cards ends.
APPRAISE_PROGRESS = f"{ENGINE_KEY}.appraise_progress"
add_sentences(
    {
        "en": {APPRAISE_PROGRESS: "Judging how strong the evidence is: {done} of {total} papers."},
        "vi": {APPRAISE_PROGRESS: "Đang đánh giá độ mạnh của bằng chứng: {done}/{total} bài."},
    }
)

_SHOWN = 6

SYSTEM = f"""\
You appraise studies quickly from their evidence cards. A card holds what the abstract reports,
nothing more; judge only from it. Answer by calling finish with one appraisal per card.

Rules, all checked by code:
- The appraisals have exactly the card_ids of the task: each once, none missing, none extra.
- design is one of {", ".join(d.value for d in Design)}.
- risk_of_bias is low, some_concerns or high. When the card is too thin to tell, choose
  some_concerns and say so in the reason.
- population_match is true only when the study's population is the review population given in the
  task; false otherwise, also when the card does not report a population.
- reason is one short sentence that names what drove the judgment.

{RULE}"""


class AppraisalBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    appraisals: list[Appraisal]


class AppraiseArgs(BaseModel):
    card_ids: list[str] = Field(
        default_factory=list,
        description="Cards to appraise; empty means every card that carries an effect and has no "
        "appraisal. A card with no effect is appraised only when you name it.",
    )


def _id_problems(
    got: list[str],
    expected: list[str],
    missing_text: str,
    extra_text: str,
    allowed: list[str] | None = None,
):
    """``allowed`` are the ids that may be present beyond ``expected``: no extra for them."""
    problems: list[str] = []
    missing = [i for i in expected if i not in got]
    extra = sorted({i for i in got if i not in (expected if allowed is None else allowed)})
    repeated = sorted({i for i in got if got.count(i) > 1})
    if missing:
        problems.append(f"{missing_text}: {missing[:_SHOWN]}")
    if extra:
        problems.append(f"{extra_text}: {extra[:_SHOWN]}")
    if repeated:
        problems.append(f"more than one appraisal for: {repeated[:_SHOWN]}")
    return problems


async def _appraise(ctx: Any, args: AppraiseArgs) -> dict[str, Any]:
    ws = current_workspace()
    raw = ws.get("protocol")
    if raw is None:
        return {"error": "there is no protocol yet; write and lock it first"}
    # The population of the first protocol version: later versions may widen it to admit
    # comparable studies, and a study is compared with the population the question started from.
    first = ws.versions("protocol")[0] if ws.versions("protocol") else raw
    population = Protocol.model_validate(first).peco.population
    cards = {c.card_id: c for c in (Card.model_validate(x) for x in ws.get("cards") or [])}
    done = {a.card_id: a for a in (Appraisal.model_validate(x) for x in ws.get("appraisals") or [])}
    if args.card_ids:
        unknown = [i for i in args.card_ids if i not in cards]
        if unknown:
            return {"error": f"these cards do not exist: {unknown}"}
        wanted = list(dict.fromkeys(args.card_ids))
    else:
        wanted = [i for i in _carrying(ws.get("cards")) if i not in done]
    size = ctx.settings.screening_batch
    failed: list[dict[str, Any]] = []
    appraised: list[str] = []
    gate = asyncio.Semaphore(ctx.settings.screening_concurrency)
    # the budget that ended the reading: a batch already running finishes and is stored, a batch
    # that has not started stays pending, and the call ends with this stop once the running ones end
    stopped: list[BaseException] = []

    async def batch_of(start: int) -> None:
        ids = wanted[start : start + size]
        nonce = nonce_for(ctx, f"appraise-{start // size + 1}")
        task = {
            "review_population": population,
            "cards": [
                frame_quotes(
                    cards[i].model_dump(mode="json", exclude={"record_id", "scope"}), nonce
                )
                for i in ids
            ],
        }

        def check(batch: AppraisalBatch, trace: Any, _ids: list[str] = ids) -> list[str]:
            got = [a.card_id for a in batch.appraisals]
            return _id_problems(
                got, _ids, "no appraisal for", "appraisals for cards that are not in the task"
            )

        async with gate:
            # a batch asks the budget when its turn comes, after the batches that ended before it
            # have charged theirs; the batches already running were admitted with room
            try:
                if stopped:
                    return
                ctx.budget.ensure_open()
                result = await run_call(
                    ctx,
                    f"appraise-{start // size + 1}",
                    role="stage",
                    system=SYSTEM,
                    task=task,
                    finish=Finish(AppraisalBatch, check),
                    call_options=reading_options(ctx),
                )
            except (BudgetExhausted, StageCapReached) as stop:
                stopped.append(stop)
                return
        if result.output is None:
            failed.append({"card_ids": ids, "reason": result.reason})
        else:
            done.update({a.card_id: a for a in result.output.appraisals})
            appraised.extend(ids)
            # a valid batch is stored before its progress is reported, so a later call reuses it
            _store(ws, cards, done)
        saved, lost = len(appraised), sum(len(f["card_ids"]) for f in failed)
        ctx.emit(
            APPRAISE_PROGRESS,
            {
                "done": saved,
                "total": len(wanted),
                "failed": lost,
                "pending": len(wanted) - saved - lost,
            },
            summary=narrate(
                ctx,
                APPRAISE_PROGRESS,
                f"appraisal: {saved} of {len(wanted)} cards saved, {lost} failed",
                done=saved,
                total=len(wanted),
            ),
        )

    # the batches are independent calls: they run side by side and each is stored as it ends
    jobs = [asyncio.ensure_future(batch_of(start)) for start in range(0, len(wanted), size)]
    try:
        await asyncio.gather(*jobs)
    except BaseException:
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
        raise
    if stopped:
        raise stopped[0]
    # The appraisal of a card that is gone (its record left the review) goes with the card.
    stale = any(i not in cards for i in done)
    if stale or (ws.get("appraisals") is None and not wanted):
        _store(ws, cards, done)
    lost = sum(len(f["card_ids"]) for f in failed)
    got: dict[str, Any] = {
        "appraised": appraised,
        "failed": failed,
        "saved": len(appraised),
        "failed_cards": lost,
        "pending": len(wanted) - len(appraised) - lost,
    }
    if ctx.budget.over:
        # batches run side by side, so those already running when the budget ran out finished
        # and are stored: the spend went past the budget by their calls
        got["over_budget_tokens"] = ctx.budget.used - ctx.budget.limit
        got["note"] = (
            "the budget ran out while batches were running; they finished and are stored, "
            "and the spend went past the budget by their tokens"
        )
    return got


def _store(ws: Workspace, cards: dict[str, Card], done: dict[str, Appraisal]) -> None:
    ordered = [done[i] for i in cards if i in done]
    ws.put("appraisals", [a.model_dump(mode="json") for a in ordered], Actor.agent)


def _carrying(raw: list[dict[str, Any]] | None) -> list[str]:
    """The ids of the cards that carry an effect: the quantitative appraisal serves the map, the
    effect range and the prior, which read effects. A card without one is appraised only when the
    agent names it."""
    return [c["card_id"] for c in raw or [] if c.get("effects")]


def cards_without_appraisal(ws: Workspace) -> list[str]:
    """The ids of the cards that carry an effect and have no stored appraisal."""
    done = {a["card_id"] for a in ws.get("appraisals") or []}
    return [i for i in _carrying(ws.get("cards")) if i not in done]


def appraisal_pending(ws: Workspace) -> bool:
    """Whether a card that carries an effect has no appraisal, or an appraisal outlives its card;
    cards stored empty get an empty appraisal."""
    if ws.get("cards") is None:
        return False
    cards = {c["card_id"] for c in ws.get("cards") or []}
    done = {a["card_id"] for a in ws.get("appraisals") or []}
    return (
        ws.get("appraisals") is None
        or bool(set(_carrying(ws.get("cards"))) - done)
        or bool(done - cards)
    )


def check_appraisal(ws: Workspace) -> CheckResult:
    """Every card that carries an effect has exactly one appraisal, and no appraisal belongs to a
    card that does not exist."""
    raw = ws.get("cards")
    if raw is None:
        return CheckResult(False, "there are no cards, so nothing can be appraised")
    every = [Card.model_validate(x).card_id for x in raw]
    ids = _carrying(raw)
    got = [Appraisal.model_validate(x).card_id for x in ws.get("appraisals") or []]
    problems = _id_problems(
        got,
        ids,
        "cards that carry an effect, without an appraisal",
        "appraisals for cards that do not exist",
        every,
    )
    if problems:
        if (
            (ws.get(REVIEW_LIMIT) or {}).get("reason")
            and len(problems) == 1
            and not set(got) - set(ids)
        ):
            # the stage budget stopped the reading: a stated limit, which no repair can lift
            return CheckResult(False, problems[0], not_applicable=True)
        return CheckResult(False, "; ".join(problems))
    if not ids:
        return CheckResult(True, empty="0 cards: no study was appraised")
    return CheckResult(True)
