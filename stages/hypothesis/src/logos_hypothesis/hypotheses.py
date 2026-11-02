"""Hypotheses of the review: proposed on a cell of the evidence map, checked by code against the
map, the cards and the dataset, checked for prior art, and chosen as a set.

Code sets every id, key and number. A model supplies the statement, the draft estimand, the
falsification and the confounders; the guards below refuse what the cards or the dictionary do
not back."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType
from logos_contract.artifacts.evidence import claim_key
from logos_contract.artifacts.hypothesis import Construct, Falsify, HypothesisVariables
from logos_contract.handoff import ContributionType
from logos_engine import Finish, Tool, run_call
from logos_engine.agent import Trace
from logos_engine.context import RunContext
from logos_engine.harness import Actor, CheckResult, HarnessTool, Workspace, current_workspace
from logos_engine.quotes import MIN_QUOTE_WORDS, normalise_quote
from pydantic import BaseModel, Field

from logos_hypothesis.evidence.evidence_map import contribution_type
from logos_hypothesis.evidence.models import MapCell, Protocol
from logos_hypothesis.framing import RULE, frame, nonce_for
from logos_hypothesis.literature.models import LiteraturePort, make_paper_id
from logos_hypothesis.settings import HypothesisSettings

PROPOSE = ActionType(name="hypothesis.propose", group=ActionGroup.object_drafting)
CHECK_PRIOR_ART = ActionType(name="hypothesis.check_prior_art", group=ActionGroup.read_compute)
SELECT_SET = "hypothesis.select_set"

MIN_SET = 2
_SHOWN_PROBLEMS = 6
_PRIOR_ART_PAPERS = 8

PRIOR_ART_SYSTEM = f"""\
You check one hypothesis for prior art. The task gives the hypothesis, its exposure and outcome,
the review population and some papers with their abstracts. Decide whether one of the papers
already tests the same exposure and outcome in the same population.

Rules, all checked by code:
- Answer by calling finish with paper_id and quote.
- paper_id is the id of one paper of the task, or null when no paper tests the same exposure and
  outcome in the same population. Then quote is null.
- quote is a passage of at least four words, copied word for word from that paper's abstract, that
  shows it tests the same exposure and outcome in the same population.

{RULE}"""


class Confounder(BaseModel):
    name: str
    #: The cards that report this confounder for the cell.
    card_ids: list[str] = Field(default_factory=list)


class Estimand(BaseModel):
    population: str
    exposure_contrast: str
    outcome: str
    summary_measure: str


SetAsideReason = Literal[
    "instrument",
    "mediator",
    "collider",
    "after_outcome",
    "no_cause",
    "same_as_included",
    "identifier",
]


class SetAside(BaseModel):
    column: str
    reason: SetAsideReason = Field(
        description=(
            "instrument: affects only the exposure; mediator: lies on the path from exposure to "
            "outcome; collider: caused by both; after_outcome: measured after the outcome; "
            "no_cause: no cause of the exposure or the outcome; same_as_included: repeats a "
            "covariate already included; identifier: a key or free text."
        )
    )


class ProposeArgs(BaseModel):
    statement: str
    claim_type: Literal["association", "causal", "prediction"]
    exposure: str = Field(description="Key of an exposure concept of the protocol (a map cell).")
    outcome: str = Field(description="Key of an outcome concept of the protocol (a map cell).")
    card_ids: list[str] = Field(default_factory=list, description="Cards of that cell it rests on.")
    variables: HypothesisVariables = Field(
        description="Dataset columns for the exposure, the outcome and the covariates."
    )
    covariates_set_aside: list[SetAside] = Field(
        default_factory=list,
        description=(
            "With a dataset: every dictionary column that is neither the exposure, the outcome "
            "nor a covariate, each with the reason it is not adjusted for. Covariates plus this "
            "list cover every other column exactly once."
        ),
    )
    draft_estimand: Estimand
    prediction: Literal["> 0", "< 0", "!= 0", "≈ 0"]
    falsify: Falsify
    confounders: list[Confounder] = Field(default_factory=list)
    constructs: list[Construct] = Field(default_factory=list)


class PriorArtArgs(BaseModel):
    hypothesis_id: str


class SelectArgs(BaseModel):
    ids: list[str]
    primary: str


class _PriorArtAnswer(BaseModel):
    paper_id: str | None = None
    quote: str | None = None


# -- the stored hypotheses ----------------------------------------------------------------------


def _hypotheses(ws: Workspace) -> list[dict[str, Any]]:
    return ws.get("hypotheses") or []


def _cell(ws: Workspace, exposure: str, outcome: str) -> MapCell | None:
    cells = (ws.get("evidence_map") or {}).get("cells") or []
    found = next((c for c in cells if c["exposure"] == exposure and c["outcome"] == outcome), None)
    return MapCell.model_validate(found) if found else None


def _dictionary(snapshot: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The dictionary rows by column name, in dictionary order."""
    return {str(row["column"]): row for row in snapshot.get("dictionary") or [] if "column" in row}


def _pair(h: dict[str, Any]) -> tuple[str, str]:
    return h["exposure"], h["outcome"]


def _offered_pairs(ws: Workspace) -> int:
    """How many exposure-outcome pairs of the map the dataset can test (all of them without a
    dataset)."""
    cells = (ws.get("evidence_map") or {}).get("cells") or []
    return sum(1 for c in cells if c.get("testable") is not False)


def _wanted_pairs(ws: Workspace) -> int:
    limits = ws.get("limits") or {}
    return limits.get("hypotheses_min", HypothesisSettings().hypotheses_min)


def _pool_floor(ws: Workspace) -> int:
    """The least number of distinct pairs the pool holds: ``hypotheses_min``, capped by the pairs
    the dictionary offers."""
    return min(_wanted_pairs(ws), _offered_pairs(ws))


def _selection_floor(ws: Workspace) -> int:
    """The least number of distinct pairs a selection holds: ``hypotheses_min``, capped by the
    pairs of the pool."""
    return min(_wanted_pairs(ws), len({_pair(h) for h in _hypotheses(ws)}))


def _accounting_problems(h: dict[str, Any], dictionary: dict[str, dict[str, Any]]) -> list[str]:
    """Every dictionary column other than the exposure and the outcome is a covariate or is set
    aside with a reason, exactly once, and none measured after the outcome is a covariate."""
    variables = h["variables"]
    used = [*variables["exposure"], *variables["outcome"]]
    covariates = list(variables["covariates"])
    listed = [*covariates, *(s["column"] for s in h.get("covariates_set_aside") or [])]
    problems: list[str] = []
    if repeated := sorted({c for c in listed if listed.count(c) > 1}):
        problems.append(
            f"these columns are in covariates or covariates_set_aside more than once: {repeated}"
        )
    if taken := sorted(set(listed) & set(used)):
        problems.append(
            f"the exposure and outcome columns are neither covariates nor set aside: {taken}"
        )
    if missing := [c for c in dictionary if c not in used and c not in listed]:
        problems.append(
            f"{len(missing)} dictionary columns are in neither covariates nor "
            f"covariates_set_aside; put each in one of them, with a reason when set aside: "
            f"{missing}"
        )
    if after := [c for c in covariates if dictionary.get(c, {}).get("time_axis") == "after"]:
        problems.append(
            f"these columns are measured after the outcome, so they cannot be covariates; set "
            f"them aside with the reason after_outcome: {after}"
        )
    return problems


def hypothesis_problems(h: dict[str, Any], ws: Workspace) -> list[str]:
    """Why a stored hypothesis is not backed by the map, the cards or the dataset (empty when it
    is)."""
    problems: list[str] = []
    cell = _cell(ws, h["exposure"], h["outcome"])
    if cell is None:
        return [f"the evidence map has no cell {h['exposure']} x {h['outcome']}"]
    outside = [i for i in h["card_ids"] if i not in cell.card_ids]
    if outside:
        problems.append(
            f"these cards are not in the cell {cell.exposure} x {cell.outcome}: {outside}"
        )
    snapshot = ws.get("snapshot")
    if snapshot is not None:
        dictionary = _dictionary(snapshot)
        variables = h["variables"]
        named = {c for key in ("exposure", "outcome", "covariates") for c in variables[key]}
        named |= {s["column"] for s in h.get("covariates_set_aside") or []}
        if unknown := sorted(named - set(dictionary)):
            problems.append(f"these variables are not in the dataset dictionary: {unknown}")
        problems += _accounting_problems(h, dictionary)
        if not variables["exposure"] or not variables["outcome"]:
            problems.append("list the dataset columns of the exposure and of the outcome")
        if not cell.testable:
            problems.append(
                f"the cell {cell.exposure} x {cell.outcome} is not testable with the dataset"
            )
    cards = {c["card_id"] for c in ws.get("cards") or []}
    if not h["confounders"]:
        problems.append(
            "a causal claim holds only as an effect under stated assumptions: name at least one "
            "confounder, a cause of both exposure and outcome that the claim assumes away or "
            "adjusts for"
            if h["claim_type"] == "causal"
            else "name at least one confounder"
        )
    for confounder in h["confounders"]:
        missing = [i for i in confounder["card_ids"] if i not in cards]
        if not confounder["card_ids"] or missing:
            problems.append(
                f"confounder {confounder['name']!r} must cite existing cards"
                + (f"; not found: {missing}" if missing else "")
            )
    falsify = h["falsify"]
    if not falsify["text"].strip():
        problems.append("the falsification text is empty")
    if not falsify["unit"].strip():
        problems.append("the falsification unit is empty")
    if len(falsify["zone"]) != 2:
        problems.append("the falsification zone must have two values")
    empty = [k for k, v in h["draft_estimand"].items() if not str(v).strip()]
    if empty:
        problems.append(f"the draft estimand has empty fields: {empty}")
    return problems


def check_hypotheses(ws: Workspace) -> CheckResult:
    """At least two hypotheses, on as many distinct exposure-outcome pairs as the floor asks,
    each backed, with distinct claims."""
    found = _hypotheses(ws)
    if len(found) < MIN_SET:
        return CheckResult(False, f"{len(found)} hypotheses; propose at least {MIN_SET}")
    problems: list[str] = []
    pairs = {_pair(h) for h in found}
    if len(pairs) < (floor := _pool_floor(ws)):
        problems.append(
            f"{len(pairs)} distinct exposure-outcome pairs; propose hypotheses on at least "
            f"{floor} (hypotheses_min {_wanted_pairs(ws)}, {_offered_pairs(ws)} pairs the "
            "dictionary can test), or call cannot_repair when the question names one exposure"
        )
    keys = [h["claim_key"] for h in found]
    if repeated := sorted({k for k in keys if keys.count(k) > 1}):
        problems.append(f"claim keys are not distinct: {repeated}")
    for h in found:
        problems += [f"{h['id']}: {p}" for p in hypothesis_problems(h, ws)]
    if not problems:
        return CheckResult(True)
    more = len(problems) - _SHOWN_PROBLEMS
    shown = "; ".join(problems[:_SHOWN_PROBLEMS]) + (f"; and {more} more" if more > 0 else "")
    return CheckResult(False, shown)


def record_hypothesis(
    ws: Workspace, args: ProposeArgs, actor: Actor = Actor.agent
) -> dict[str, Any]:
    """Store a hypothesis for a cell of the map, or return the plain reason it is refused. The
    researcher adds one the same way with ``Actor.user``."""
    if ws.get("evidence_map") is None:
        return {"error": "the evidence map is not built; call build_map first"}
    cell = _cell(ws, args.exposure, args.outcome)
    if cell is None:
        return {"error": f"the evidence map has no cell {args.exposure} x {args.outcome}"}
    user = actor is Actor.user
    found = _hypotheses(ws)
    stored: dict[str, Any] = {
        "id": f"H{len(found) + 1}",
        "origin": "user" if user else "literature",
        "statement": args.statement,
        "claim_type": args.claim_type,
        "exposure": args.exposure,
        "outcome": args.outcome,
        "card_ids": list(args.card_ids),
        "variables": args.variables.model_dump(mode="json"),
        "covariates_set_aside": [s.model_dump(mode="json") for s in args.covariates_set_aside],
        "draft_estimand": args.draft_estimand.model_dump(mode="json"),
        "prediction": args.prediction,
        "falsify": args.falsify.model_dump(mode="json"),
        "confounders": [c.model_dump(mode="json") for c in args.confounders],
        "constructs": [c.model_dump(mode="json") for c in args.constructs],
        "contribution_type": (
            ContributionType.user_defined if user else contribution_type(cell)
        ).value,
        "claim_key": claim_key([args.exposure], [args.outcome], args.prediction),
        "prior_effect_range": None,
        "evidence_trail": [
            {
                "cell": {"exposure": args.exposure, "outcome": args.outcome},
                "card_ids": list(args.card_ids),
            }
        ],
        "prior_art": None,
    }
    if problems := hypothesis_problems(stored, ws):
        return {"error": "; ".join(problems)}
    same = next((h["id"] for h in found if h["claim_key"] == stored["claim_key"]), None)
    if same:
        return {"error": f"{same} already makes the claim {stored['claim_key']}; propose another"}
    ws.put("hypotheses", [*found, stored], actor)
    return {"id": stored["id"], "claim_key": stored["claim_key"]}


def _propose(ctx: RunContext, args: ProposeArgs) -> dict[str, Any]:
    return record_hypothesis(current_workspace(), args)


# -- prior art ----------------------------------------------------------------------------------


def _labels(protocol: Protocol, h: dict[str, Any]) -> tuple[str, str]:
    exposure = next((c.label for c in protocol.exposures if c.key == h["exposure"]), h["exposure"])
    outcome = next((c.label for c in protocol.outcomes if c.key == h["outcome"]), h["outcome"])
    return exposure, outcome


def _prior_art(
    literature: Callable[[RunContext], LiteraturePort],
) -> Callable[[RunContext, PriorArtArgs], Awaitable[dict[str, Any]]]:
    async def run(ctx: RunContext, args: PriorArtArgs) -> dict[str, Any]:
        ws = current_workspace()
        found = _hypotheses(ws)
        index = next((i for i, h in enumerate(found) if h["id"] == args.hypothesis_id), None)
        if index is None:
            return {"error": f"there is no hypothesis {args.hypothesis_id}"}
        raw = ws.get("protocol")
        if raw is None:
            return {"error": "there is no protocol yet"}
        protocol = Protocol.model_validate(raw)
        exposure, outcome = _labels(protocol, found[index])
        report = await literature(ctx).search(
            [f"{exposure} {outcome}", f"{exposure} {outcome} {protocol.peco.population}"],
            limit=ctx.settings.literature_max_results_per_query,
            year_min=protocol.year_min,
        )
        shown = {
            make_paper_id(p.doi, p.arxiv_id, p.title): p
            for p in report.papers
            if p.abstract.strip()
        }
        shown = dict(list(shown.items())[:_PRIOR_ART_PAPERS])
        if not shown:
            return {"hypothesis_id": args.hypothesis_id, "prior_art": None, "papers_checked": 0}

        def check(answer: _PriorArtAnswer, trace: Trace) -> list[str]:
            if answer.paper_id is None:
                return ["quote must be null when paper_id is null"] if answer.quote else []
            if answer.paper_id not in shown:
                return [f"paper_id {answer.paper_id!r} is not one of {sorted(shown)}"]
            quote = (answer.quote or "").strip()
            if len(quote.split()) < MIN_QUOTE_WORDS:
                return [f"quote must be a passage of at least {MIN_QUOTE_WORDS} words"]
            if normalise_quote(quote) not in normalise_quote(shown[answer.paper_id].abstract):
                return ["quote is not in the abstract of that paper word for word"]
            return []

        nonce = nonce_for(ctx, f"prior-art-{args.hypothesis_id}")
        result = await run_call(
            ctx,
            f"prior-art-{args.hypothesis_id}",
            role="review",
            system=PRIOR_ART_SYSTEM,
            task={
                "hypothesis": found[index]["statement"],
                "exposure": exposure,
                "outcome": outcome,
                "review_population": protocol.peco.population,
                "papers": [
                    {
                        "paper_id": pid,
                        "title": frame(p.title, nonce),
                        "year": p.year,
                        "abstract": frame(p.abstract, nonce),
                    }
                    for pid, p in shown.items()
                ],
            },
            finish=Finish(_PriorArtAnswer, check),
        )
        if result.output is None:
            return {"error": f"the prior-art judge gave no valid answer: {result.reason}"}
        verdict = result.output
        if verdict.paper_id is not None:
            paper = shown[verdict.paper_id]
            updated = {
                **found[index],
                "contribution_type": ContributionType.replication.value,
                "prior_art": {
                    "paper_id": verdict.paper_id,
                    "title": paper.title,
                    "quote": verdict.quote,
                },
            }
            ws.put("hypotheses", [*found[:index], updated, *found[index + 1 :]], Actor.agent)
        return {
            "hypothesis_id": args.hypothesis_id,
            "prior_art": verdict.paper_id,
            "papers_checked": len(shown),
        }

    return run


# -- the selected set ---------------------------------------------------------------------------


def _set_problems(ws: Workspace, ids: list[str], primary: str) -> list[str]:
    by_id = {h["id"]: h for h in _hypotheses(ws)}
    problems: list[str] = []
    if len(ids) < MIN_SET:
        problems.append(f"select at least {MIN_SET} hypotheses")
    if unknown := [i for i in ids if i not in by_id]:
        problems.append(f"these hypotheses do not exist: {unknown}")
    if len(set(ids)) != len(ids):
        problems.append("an id is selected twice")
    keys = [by_id[i]["claim_key"] for i in dict.fromkeys(ids) if i in by_id]
    if len(set(keys)) != len(keys):
        problems.append("the selected hypotheses must make distinct claims")
    pairs = {_pair(by_id[i]) for i in ids if i in by_id}
    if len(pairs) < (floor := _selection_floor(ws)):
        problems.append(
            f"the selection holds {len(pairs)} distinct exposure-outcome pairs; select "
            f"hypotheses on at least {floor} (every pair proposed, unless the researcher drops one)"
        )
    if primary not in ids:
        problems.append(f"the primary hypothesis {primary!r} must be one of the selected ones")
    return problems


def _select_set(ctx: RunContext, args: SelectArgs) -> dict[str, Any]:
    ws = current_workspace()
    if problems := _set_problems(ws, args.ids, args.primary):
        return {"error": "; ".join(problems)}
    ws.put("selected_set", {"ids": list(args.ids), "primary": args.primary}, Actor.agent)
    return {"ok": True, "ids": args.ids, "primary": args.primary}


def check_selected_set(ws: Workspace) -> CheckResult:
    selected = ws.get("selected_set")
    if selected is None:
        return CheckResult(False, "no set of hypotheses is selected; call select_set")
    problems = _set_problems(ws, selected["ids"], selected["primary"])
    return CheckResult(False, "; ".join(problems)) if problems else CheckResult(True)


def hypothesis_tools(literature: Callable[[RunContext], LiteraturePort]) -> list[HarnessTool]:
    propose = Tool(
        "propose_hypothesis",
        "Propose a hypothesis on one cell of the evidence map. Code sets the id, the claim key, "
        "the contribution type and the prior effect range. It is refused when the cell, the "
        "cards, the dataset columns, the confounders or the falsification do not hold. With a "
        "dataset, every dictionary column other than the exposure and the outcome is either a "
        "covariate (a cause of the exposure, the outcome or both, measured before the outcome) "
        "or in covariates_set_aside with a reason, exactly once; the refusal names the missing "
        "columns.",
        ProposeArgs,
        _propose,
        mutates=True,
    )
    prior_art = Tool(
        "check_prior_art",
        "Search the literature for a paper that already tests the hypothesis's exposure and "
        "outcome in the same population. A confirmed paper makes the hypothesis a replication; "
        "the hypothesis stays.",
        PriorArtArgs,
        _prior_art(literature),
        mutates=True,
    )
    select = Tool(
        "select_set",
        "Select the hypotheses to hand to experiment design and name the primary one. The "
        "selection holds at least hypotheses_min distinct exposure-outcome pairs, or every pair "
        "proposed when there are fewer.",
        SelectArgs,
        _select_set,
        mutates=True,
    )
    return [
        HarnessTool(propose, PROPOSE.name),
        HarnessTool(prior_art, CHECK_PRIOR_ART.name),
        HarnessTool(select, SELECT_SET),
    ]
