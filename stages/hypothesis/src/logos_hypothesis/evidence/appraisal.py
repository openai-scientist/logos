"""Rapid appraisal: a model judges the design, the risk of bias and the population match of each
card, in batches. The label says it is a rapid appraisal, not a full risk-of-bias assessment."""

from __future__ import annotations

from typing import Any

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Finish, Tool, run_call
from logos_engine.harness import (
    Actor,
    CheckResult,
    HarnessTool,
    Workspace,
    current_workspace,
)
from logos_engine.narrate import add as add_sentences
from logos_engine.narrate import narrate
from pydantic import BaseModel, ConfigDict, Field

from logos_hypothesis.framing import RULE, frame_quotes, nonce_for
from logos_hypothesis.names import ENGINE_KEY

from .models import Appraisal, Card, Design, Protocol

APPRAISE = ActionType(name="hypothesis.appraise", group=ActionGroup.content_judgment)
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
        description="Cards to appraise; empty means every card without an appraisal.",
    )


def _id_problems(got: list[str], expected: list[str], missing_text: str, extra_text: str):
    problems: list[str] = []
    missing = [i for i in expected if i not in got]
    extra = sorted({i for i in got if i not in expected})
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
        wanted = [i for i in cards if i not in done]
    size = ctx.settings.screening_batch
    failed: list[dict[str, Any]] = []
    appraised: list[str] = []
    for start in range(0, len(wanted), size):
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

        result = await run_call(
            ctx,
            f"appraise-{start // size + 1}",
            role="stage",
            system=SYSTEM,
            task=task,
            finish=Finish(AppraisalBatch, check),
        )
        ended = start + len(ids)
        ctx.emit(
            APPRAISE_PROGRESS,
            {"done": ended, "total": len(wanted)},
            summary=narrate(
                ctx,
                APPRAISE_PROGRESS,
                f"appraisal: {ended} of {len(wanted)} cards",
                done=ended,
                total=len(wanted),
            ),
        )
        if result.output is None:
            failed.append({"card_ids": ids, "reason": result.reason})
            continue
        done.update({a.card_id: a for a in result.output.appraisals})
        appraised += ids
    # The appraisal of a card that is gone (its record left the review) goes with the card.
    stale = any(i not in cards for i in done)
    if appraised or stale or (ws.get("appraisals") is None and not wanted):
        ordered = [done[i] for i in cards if i in done]
        ws.put("appraisals", [a.model_dump(mode="json") for a in ordered], Actor.agent)
    return {"appraised": appraised, "failed": failed}


def appraisal_tools() -> list[HarnessTool]:
    tool = Tool(
        "appraise",
        "Appraise the design, risk of bias and population match of cards. With no card_ids it "
        "covers every card that has no appraisal yet.",
        AppraiseArgs,
        _appraise,
    )
    return [HarnessTool(tool, APPRAISE.name)]


def appraise_call(ws: Workspace) -> tuple[str, AppraiseArgs] | None:
    """The appraisal of every card that has none, and the removal of the appraisal of a card that
    is gone: the call the tool makes with no card ids. Cards stored empty get an empty appraisal."""
    if ws.get("cards") == [] and ws.get("appraisals") is None:
        return ("appraise", AppraiseArgs())
    done = {a["card_id"] for a in ws.get("appraisals") or []}
    cards = {c["card_id"] for c in ws.get("cards") or []}
    return ("appraise", AppraiseArgs()) if cards ^ done else None


def check_appraisal(ws: Workspace) -> CheckResult:
    """Every card has exactly one appraisal."""
    raw = ws.get("cards")
    if raw is None:
        return CheckResult(False, "there are no cards, so nothing can be appraised")
    ids = [Card.model_validate(x).card_id for x in raw]
    got = [Appraisal.model_validate(x).card_id for x in ws.get("appraisals") or []]
    problems = _id_problems(
        got, ids, "cards without an appraisal", "appraisals for cards that do not exist"
    )
    return CheckResult(False, "; ".join(problems)) if problems else CheckResult(True)
