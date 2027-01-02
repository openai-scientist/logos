"""The tools of a data Workspace that read what the checks found and change the table: the findings
with the options measured, one write of the recipe, one decision on what waits, the seal, the
verification, the patterns, the look at the outcome and the multiverse.

Every tool carries its labels (``reads_outcome``, ``changes_data``, ``decision``) and a title, so a
call shows on the Workspace's stream and the ones the researcher decides wait for them. A result
gives ids, names and values, and what an item was refused for beside the items that were taken.
The seal decides which rows the outcome may be read on: each read goes through the core's gate and
is a recorded ``Look``."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from logos_agent import Refused, Result, Role, ToolSpec, caller_of, tool
from logos_data.kinds import ATTENTION, attention
from logos_data.objects import NO_REASON, PatternStatus
from logos_dataset import structured_text, told
from logos_dataset.cleaning import AFTER_SEEING
from logos_dataset.phases import PLAN
from logos_dataset.seal import NotSealed
from logos_dataset.steps import MISSING_REASONS, STEP_WORDS
from logos_dataset.verify import NAMES
from pydantic import BaseModel, Field

from management.workspace import objects
from management.workspace.ask import answered
from management.workspace.data import contract, service
from management.workspace.data.applied import cleaning_policy, record_applied
from management.workspace.data.cite import Citations, Evidence, card, open_result
from management.workspace.data.jobs import KNOWN, jobs_of
from management.workspace.data.sandbox import STARTS_AGAIN
from management.workspace.data.store import data_id
from management.workspace.exposure import OPEN
from management.workspace.models import Workspace
from management.workspace.record import Actor, core_id, study_reads

#: the most findings one read lists; it says how to read on
FINDINGS_SHOWN = 80
#: the most doubtful labels one read lists by row
LABELS_SHOWN = 100
#: What a tool built on the exploration rows says when the seal is not decided: what to do next.
NEEDS_SEAL = (
    "this is built on the exploration rows, so decide the seal first (data_seal; method none "
    "keeps every row together). A look at the outcome needs no seal, but it reads every row, so no "
    "row can be kept unseen for a confirmation after it"
)
#: What recording a pattern about the outcome says to do next, by what is left of it.
UNTESTED = (
    "no other explanation was tried for it: test the one that fits best with your own code and "
    "record it again, or hand it on saying so"
)
UNTIED = "say what it is worth (assess), and hand on the question it raises, if it raises one"
AFTER_TEST = {
    "holds": "hand it on; then the next difference that matters for the question, if one is left",
    "weaker": (
        "what part is left, and where: if it differs between rows or rests on how the test was "
        "cut, run that test and record the pattern again; else hand it on as it stands"
    ),
    "falls": "look at what accounts for it instead: that is the lead now",
    "cannot_tell": (
        "see whether a narrower comparison in these rows can separate the two; if none can, work "
        "out how large the unknown would have to be to change the answer, and set it beside the "
        "values these rows hold: that goes on as a limitation, an assumption and no proof"
    ),
}
#: What an applied change means for the figures read before it.
READ_AGAIN = (
    "figures read before this change are of the table before it: read them again from the changed "
    "table (clean_exploration.csv, after data_load_outcome) before you show or repeat them"
)
CAST_THEM = (
    "the next step reads these as words, not amounts, whatever their meaning says: cast the ones "
    "that are amounts (data_propose); codes stay as they are"
)
WHY_WHATEVER = (
    "proposed after the outcome was seen: say in whatever_outcome why it is right whatever the "
    "outcome showed (data_decide)"
)
Columns = list[str]
Ids = Annotated[
    list[str],
    Field(
        description="Ids of what says it is right: a run of your code, a finding, a document's "
        "sha256, or column:<name> for a meaning a source or the researcher gave: keep their "
        "answer there first, with data_describe_columns."
    ),
]


# ---- the steps of a recipe -------------------------------------------------------------------


class Pair(BaseModel):
    old: str
    new: str | None


class Condition(BaseModel):
    """What another column of the row holds: at_least and at_most count their own value."""

    column: str
    at_least: float | None = None
    at_most: float | None = None
    is_: Annotated[list[str | float] | None, Field(alias="is")] = None


Where = Annotated[
    list[Condition],
    Field(
        description="On the outcome alone: only the rows that meet every condition, such as carat "
        "at_most 0.5, as the domain or the person who knows the data says. One step for each rule."
    ),
]


class ToMissing(BaseModel):
    """Empty the cells that stand for one reason and flag which they were (<column>__<means>)."""

    kind: Literal["to_missing"]
    columns: Columns
    values: Annotated[
        list[str | float],
        Field(
            description="The codes or words, such as 999. What the outcome cannot be is a bound "
            "(above, below), not a list of the values seen: rows kept aside may hold others."
        ),
    ] = []
    means: Annotated[
        Literal[MISSING_REASONS],  # type: ignore[valid-type]
        Field(description="What the source says the code means; unknown where no source says it."),
    ]
    below: Annotated[
        float | None,
        Field(
            description="On the outcome alone: a bound it cannot pass, from what it can be, never "
            "chosen by a result."
        ),
    ] = None
    above: float | None = None
    where: Where = []


class MapValues(BaseModel):
    """Write several spellings of one category as one."""

    kind: Literal["map_values"]
    columns: Columns
    mapping: list[Pair]


class NormalizeText(BaseModel):
    """Trim and single the spaces; lower: lower case too."""

    kind: Literal["normalize_text"]
    columns: Columns
    lower: bool = False


class Cast(BaseModel):
    """Change the type. A cell that is no number refuses it."""

    kind: Literal["cast"]
    columns: Columns
    to: Literal["int", "float", "text"]
    decimal: Annotated[
        Literal[".", ","] | None,
        Field(description="The decimal mark where thousands are grouped: 1,879 or 3.662,94."),
    ] = None


class ConvertUnits(BaseModel):
    """Multiply by factor; above or below limits it to the numbers past that bound, such as 0.001
    above 1000 for grams among kilograms."""

    kind: Literal["convert_units"]
    columns: Columns
    factor: float
    above: float | None = None
    below: float | None = None


class Clip(BaseModel):
    """Hold numbers within a fixed bound of the domain, never a percentile."""

    kind: Literal["clip"]
    columns: Columns
    lower: float | None = None
    upper: float | None = None


class ParseDate(BaseModel):
    """Write dates written several ways as YYYY-MM-DD."""

    kind: Literal["parse_date"]
    columns: Columns
    formats: Annotated[list[str], Field(description='Such as ["%Y-%m-%d", "%d/%m/%Y"].')]


class DropDuplicates(BaseModel):
    """Keep one of each group of rows equal on the columns; none named: on every column."""

    kind: Literal["drop_duplicates"]
    columns: Columns = []


class LearnedStep(BaseModel):
    """A step that learns from other rows."""

    kind: Literal["fill_mean", "standardize", "frequency_encode"]
    columns: Columns


class UnitFactor(BaseModel):
    unit: str
    factor: float


class Structure(BaseModel):
    """Read what a text column holds into new columns beside it (Skill structured-text). Cells that
    cannot be read are flagged and come back in the result."""

    kind: Literal["structure"]
    column: str
    holds: Literal[structured_text.KINDS]  # type: ignore[valid-type]
    order: Annotated[list[str] | None, Field(description="ordinal: levels, lowest first.")] = None
    outside: Annotated[
        list[str] | None, Field(description="ordinal: every level with no place in the order.")
    ] = None
    units: Annotated[
        list[UnitFactor] | None,
        Field(description="number_with_unit, duration: each unit's factor to one unit."),
    ] = None
    symbols: Annotated[list[str] | None, Field(description="currency: such as $ or USD.")] = None
    separator: Annotated[str | None, Field(description="list: what parts the items.")] = None
    yes: Annotated[list[str] | None, Field(description="boolean_variants: each yes.")] = None
    no: list[str] | None = None
    date_format: Annotated[str | None, Field(description="date_text: such as %d/%m/%Y.")] = None
    as_fraction: Annotated[bool, Field(description="percent: 45% becomes 0.45.")] = False
    decimal: Literal[".", ","] = "."

    def spec(self) -> dict[str, Any]:
        found = {
            "order": self.order, "outside": self.outside, "symbols": self.symbols,
            "units": None if self.units is None else {u.unit: u.factor for u in self.units},
            "separator": self.separator, "true": self.yes, "false": self.no,
            "format": self.date_format, "as_fraction": self.as_fraction or None,
            "decimal": None if self.decimal == "." else self.decimal,
        }  # fmt: skip
        return {k: v for k, v in found.items() if v is not None}


class CodeStep(BaseModel):
    """``def step(df): ... return df`` on the clean table without the outcome. Keep the index on the
    rows you keep. For what no other kind does; the others replay anywhere."""

    kind: Literal["code"]
    code: str


class NewColumn(BaseModel):
    """A new column of the view: the ratio of two columns, how often a level occurs, or the
    outcome's mean at each level. outcome_mean waits for the seal, is learnt on the exploration
    rows and is one recorded look, so put it last."""

    kind: Literal["feature"]
    formula: Literal["ratio", "frequency", "outcome_mean"]
    name: str
    columns: Columns


Change = (
    ToMissing | MapValues | NormalizeText | Cast | ConvertUnits | Clip | ParseDate
    | DropDuplicates | LearnedStep | Structure | CodeStep | NewColumn
)  # fmt: skip


def _params(change: Any) -> dict[str, Any]:
    """The parameters of a step of the catalogue, as the core names them."""
    given = change.model_dump(exclude={"kind", "columns"}, exclude_none=True, by_alias=True)
    if not given.get("where", True):
        del given["where"]
    if isinstance(change, MapValues):
        return {"mapping": {p.old: p.new for p in change.mapping}}
    if isinstance(change, NormalizeText):
        return {"case": "lower"} if change.lower else {}
    if "means" in given:
        given["reason"] = given.pop("means")
        given = {k: v for k, v in given.items() if k != "values" or v}
    return given


class RecipeItem(BaseModel):
    """One step of the recipe."""

    change: Change
    reason: Annotated[
        str,
        Field(
            description="Why, and the other reasonable treatment you set aside, where one exists."
        ),
    ]
    answers: Annotated[list[str], Field(description="Ids of the findings it treats.")] = []
    evidence: Ids = []
    whatever_outcome: Annotated[
        str,
        Field(description="Once the outcome was seen: why it is right whatever it showed."),
    ] = ""


# ---- patterns ----------------------------------------------------------------------------------


class PatternRecord(BaseModel):
    """What the pattern is and how you tried to break it."""

    description: Annotated[str, Field(description="With its size and rows. No hypothesis.")]
    run_id: Annotated[str, Field(description="The run that computed it.")]
    columns: Annotated[
        list[str],
        Field(
            description="Those that carry it: of a model, the ones its run shows adding something."
        ),
    ]
    size: Annotated[int, Field(description="How many rows it is on.")]
    question: Annotated[
        str | None, Field(description="The open question it raises, ending with '?'.")
    ] = None
    challenge: Annotated[
        str | None, Field(description="The other explanation you tested and what came out.")
    ] = None
    challenge_run_id: Annotated[
        str | None, Field(description="The run of your own code that tested it.")
    ] = None
    stands: Annotated[
        Literal["holds", "weaker", "falls", "cannot_tell"] | None,
        Field(description="What is left of it; cannot_tell: these rows cannot separate the two."),
    ] = None


class Assessment(BaseModel):
    """What the pattern is worth. Check it against chance before calling it relevant or an
    opportunity (worth a research question): its label says when nobody did. unstable: it does not
    hold when the rows are drawn again."""

    status: PatternStatus
    reason: Annotated[str, Field(description="What it means in practice, which no p value says.")]
    evidence: Ids = []
    duplicate_of: str | None = None


# ---- looks at the outcome ----------------------------------------------------------------------


class OutcomeChart(BaseModel):
    """Each column's relation with the outcome against what chance gives. Before or after the
    seal."""

    look: Literal["chart"]
    prediction: Annotated[
        str, Field(description="What the researcher already said they expect, in their words; the "
                   "chart needs none.")
    ] = ""  # fmt: skip
    expected: Annotated[list[str], Field(description="The columns those words name.")] = []


class Subgroups(BaseModel):
    """Groups of rows (one condition, or two) where the outcome differs from the rest, each tested
    and corrected over all of them: hypotheses, not results. Before or after the seal."""

    look: Literal["subgroups"]
    columns: Columns


class LabelIssues(BaseModel):
    """The rows whose label the other columns contradict: a signal. After the seal only."""

    look: Literal["label_issues"]


class OutcomeRange(BaseModel):
    """The smallest and largest value of a numeric outcome; with a bound, a finding of the values
    past it, which a step may answer. The checks measure it after the seal; a bound given counts
    before it too."""

    look: Literal["range"]
    low: float | None = None
    high: float | None = None
    source: Annotated[
        Evidence | None, Field(description="What says it cannot pass the bound; else the reason.")
    ] = None
    reason: str = ""
    doubted: Annotated[
        list[float],
        Field(description="Values of it nobody can say are real, asked and not known: they stay, "
              "and the result is given without them as well."),
    ] = []  # fmt: skip


Look = OutcomeChart | Subgroups | LabelIssues | OutcomeRange


def range_source(cited: dict[str, Any] | None, reason: str) -> dict[str, Any]:
    """Where a valid range comes from, as the core keeps it: a document's words, the settled
    context, or the reasoning written out."""
    if cited is None:
        return {"kind": "reasoning", "said": reason}
    return {"kind": "document" if cited.get("quote") else "context", **cited}


def _only_numbers(counts: dict[str, Any]) -> dict[str, Any]:
    """The counts of a finding without the values they are counted by."""
    return {k: v for k, v in counts.items() if not isinstance(v, dict | list | str)}


def as_change(step: dict[str, Any] | None) -> dict[str, Any] | None:
    """A step of the catalogue written as ``data_propose`` takes it."""
    if step is None:
        return None
    given = dict(step["params"])
    if "mapping" in given:
        given["mapping"] = [{"old": a, "new": b} for a, b in given["mapping"].items()]
    if "reason" in given:
        given["means"] = given.pop("reason")
    return {"kind": step["kind"], "columns": step["columns"], **given}


def data_toolkit(context) -> list[ToolSpec]:
    actor = Actor("agent", context.user_id, f"{context.role}:{context.model}")
    by = f"agent:{context.role}"
    # a decision runs once a person said yes: that person reviewed it, not the agent
    reviewer = str(context.user_id)

    def proposer() -> str:
        """Who proposes: ``agent:critic`` for a call of the critic, else the session's role."""
        return f"agent:{caller_of() or context.role}"

    floor = 0

    async def run(work, *, heavy: bool = False) -> Any:
        """``heavy``: it computes on the whole table, as the same work asked as a job does."""

        def scoped(record):
            nonlocal floor
            floor = record.floor
            return work(record)

        try:
            return await jobs_of(context.app_state).run(
                context.app_state,
                context.workspace_id,
                scoped,
                actor,
                size=None if heavy else 0,
            )
        except NotSealed as error:
            raise Refused(f"{error}: {NEEDS_SEAL}") from error
        except KNOWN as error:
            raise Refused(str(error)) from error

    cites = Citations(context, run)

    def ref(kind: str, any_id: str) -> dict[str, Any]:
        held = data_id(core_id(any_id), context.workspace_id, floor)
        return objects.ref(f"data.{kind}", held, 1)

    # ---- the findings --------------------------------------------------------------------------

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Read the findings of the checks",
        current=True,
    )
    async def data_findings(finding_ids: list[str] | None = None) -> Result:
        """The findings that read no outcome, by id: what each says, its columns, status and rows,
        what is likely wrong first; the kinds of error no check has looked for; and the values
        nobody has read yet, which no check can judge: say with data_describe_columns, in
        ``codes``, which stand for a missing one or are another spelling of another. With
        ``finding_ids``: those findings in full, and the ways to treat each, measured on the
        exploration rows before anyone decides (the step to propose, the cells and rows it changes
        and its columns after it). Ask for all you are about to decide at once."""
        unwritten = ""
        if not finding_ids and context.scope == OPEN and context.role == Role.ASSISTANT:
            unwritten = await contract.write(context)
        found = await run(service.findings)
        shown = [
            f for f in found if f["kind"] not in ("clear", "skipped") and not f["reads_outcome"]
        ]
        if not finding_ids:
            card = await run(service.coverage)
            unread = await run(service.values_to_read) if context.scope == OPEN else {}
            shown.sort(
                key=lambda f: (
                    f.get("status") != "unknown", ATTENTION.index(attention(f["kind"])), f["kind"]
                )
            )  # fmt: skip
            rest: dict[str, list[str]] = {}
            for f in shown[FINDINGS_SHOWN:]:
                rest.setdefault(f["kind"], []).append(f["id"])
            return open_result(
                context,
                {
                    "findings": [
                        {
                            "id": f["id"], "kind": f["kind"], "columns": f.get("columns") or [],
                            "status": f.get("status", "unknown"),
                            "rows": (f.get("counts") or {}).get("n_rows"),
                        }
                        for f in shown[:FINDINGS_SHOWN]
                    ],
                    **({"more": rest} if rest else {}),
                    **({"values_not_read": unread} if unread else {}),
                    **({"contract_not_written": unwritten} if unwritten else {}),
                    "unchecked_kinds": [
                        str(e["kind"]) for e in card["entries"] if e["state"] == "unchecked"
                    ],
                },
                refs=[ref("finding", f["id"]) for f in shown],
            )  # fmt: skip
        asked = list(dict.fromkeys(finding_ids))
        options = await run(lambda r: service.treatment_options(r, asked))
        hidden = await run(service.concealed)
        held = {f["id"]: f for f in shown}
        # on a column of personal data: no reason, number or step, which may hold a cell
        apart = {i for i in asked if hidden & set(held.get(core_id(i), {}).get("columns") or [])}
        keys = ("kind", "columns", "status", "counts", "reason")
        if context.scope == OPEN:
            keys += ("statistics", "documented")
        return open_result(
            context,
            {
                "findings": {
                    i: {
                        **{k: (_only_numbers(v) if k == "counts" and i in apart else v)
                           for k in (keys[:4] if i in apart else keys)
                           if (v := held.get(core_id(i), {}).get(k))},
                        "options": [
                            {
                                "option": o["option"],
                                **({"step": as_change(o["step"])} if i not in apart else {}),
                                "change": o["change"],
                                **(
                                    {"columns": o["columns"]}
                                    if context.scope == OPEN and i not in apart else {}
                                ),
                            }
                            for o in options[i]
                        ],
                    }
                    for i in asked
                }
            },
            refs=[ref("finding", i) for i in asked],
        )  # fmt: skip

    # ---- the recipe ----------------------------------------------------------------------------

    async def propose_one(item: RecipeItem) -> dict[str, Any]:
        """One item of the recipe: proposed, and applied where nobody else decides it."""
        change, who = item.change, proposer()
        if isinstance(change, NewColumn):
            made = await run(
                lambda r: service.propose_feature(
                    r, who, name=change.name, columns=change.columns,
                    kind="target_mean" if change.formula == "outcome_mean" else change.formula,
                    reason=item.reason,
                )
            )  # fmt: skip
            theirs = await run(lambda r: service.feature_waits(r, made["id"]))
            if not theirs and caller_of() != "critic":
                await run(lambda r: service.approve_feature(r, made["id"], by, None))
            return {
                "id": made["id"], "kind": "feature", "column": change.name,
                "state": "waits" if theirs or caller_of() == "critic" else "applied",
            }  # fmt: skip
        cited = {"findings": item.answers, "evidence": item.evidence}
        columns = [change.column] if isinstance(change, Structure) else []
        columns = getattr(change, "columns", columns)

        def propose(r) -> dict[str, Any]:
            if isinstance(change, Structure):
                return service.propose_text_structure(
                    r, who, column=change.column, kind=change.holds, spec=change.spec(),
                    evidence="; ".join(item.evidence), reason=item.reason,
                )  # fmt: skip
            asked = {"reason": item.reason, "outcome_free_evidence": True, **cited}
            if isinstance(change, CodeStep):
                return service.propose_code(r, who, code=change.code, **asked)
            return service.propose(
                r, who, kind=change.kind, columns=columns, params=_params(change), **asked
            )

        made = await run(
            lambda r: service.by_an_assistant(r, change.kind, columns, lambda: propose(r))
        )
        step_id = made["id"]
        out: dict[str, Any] = {"id": step_id, "kind": change.kind, "columns": made["columns"]}
        if effect := {k: n for k, n in (made.get("effect") or {}).items()
                      if n and (k != "dates" or context.scope == OPEN)}:  # fmt: skip
            out["changes"] = effect
        if effect.get("cells_to_missing"):  # where the emptied code sits, measured
            out["code_rows"] = await run(lambda r: service.code_rows(r, step_id))
        if check := made.get("check"):
            out["read"] = check
        if left := await run(lambda r: service.not_counted(r, step_id, **cited)):
            out["not_evidence"] = f"{', '.join(left)} read the outcome: no evidence for cleaning"
        if made["state"] == "in_fold":
            return {**out, "state": "in_fold"}
        reason = item.whatever_outcome.strip()
        if made.get("label") == AFTER_SEEING and not reason:
            return {**out, "state": "waits", "next": WHY_WHATEVER}
        policy = await cleaning_policy(context.app_state, context.workspace_id)
        if caller_of() == "critic" or await run(
            lambda r: service.researcher_approves(r, step_id, policy)
        ):
            return {**out, "state": "waits"}
        done = await apply_step(step_id, reason, by_agent=True)
        return {**out, "state": "applied" if done["step"]["state"] == "approved" else "in_fold"}

    async def apply_step(step_id: str, reason: str, *, by_agent: bool) -> dict[str, Any]:
        done = await run(
            lambda r: service.approve(
                r, step_id, by if by_agent else reviewer, reason or None, by_agent=by_agent
            )
        )
        if done["step"]["state"] == "rejected":
            why = done["step"]["locality"].get("message") or done["step"]["review_reason"]
            raise Refused(f"{step_id} could not be applied, the table is unchanged: {why}")
        await record_applied(
            context.app_state, context.workspace_id, done.get("applied"),
            actor_kind="agent" if by_agent else "user", actor_user_id=context.user_id,
            actor_label=f"{context.role}:{context.model}" if by_agent else None,
        )  # fmt: skip
        return done

    @tool(
        reads_outcome=False,
        changes_data="value",
        decision=True,
        title="Change the data by the recipe",
        waits=lambda _params: False,
    )
    async def data_propose(items: list[RecipeItem]) -> Result:
        """Write the cleaning recipe: every step you have ready, in the order they apply. The file
        itself never changes: a step makes a new version of the table, and can be taken back.
        A change of format, or of values on evidence that read no outcome, is applied at once.
        Whatever drops or merges rows, touches the outcome, changes values on an assumption, or is a
        new column learnt from other rows waits for the researcher (``waits``): ask them with
        data_decide. What learns from other rows is handed on to be fitted in each fold
        (``in_fold``). An item is refused alone, with why."""
        made, refused = [], {}
        for i, item in enumerate(items):
            try:
                made.append(await propose_one(item))
            except Refused as error:
                refused[f"{i}: {item.change.kind}"] = error.reason
        if not made:
            raise Refused("; ".join(f"{k}: {v}" for k, v in refused.items()) or "no step given")
        out: dict[str, Any] = {"steps": made}
        if refused:
            out["refused"] = refused
        if any(m["state"] == "applied" and m["kind"] != "feature" for m in made):
            out |= {**await still_text(), "next": READ_AGAIN}
        return open_result(
            context,
            out,
            refs=[ref("feature" if m["kind"] == "feature" else "step", m["id"]) for m in made],
        )

    async def still_text() -> dict[str, Any]:
        columns = await run(service.stored_as_text)
        said = {"columns": columns, "next": CAST_THEM}
        return {"numbers_stored_as_text": said} if columns else {}

    async def proposals() -> dict[str, dict[str, Any]]:
        """Every step and new column by its id."""

        def read(record) -> dict[str, dict[str, Any]]:
            out = {f["id"]: {**f, "feature": True} for f in service.features(record)}
            return out | {s["id"]: s for s in service.steps(record)}

        return await run(read)

    async def undecidable(arguments) -> str | None:
        """Why these cannot be decided as asked, told before the researcher sees a card."""
        given = dict(arguments or {})
        approve, reject = given.get("approve") or [], given.get("reject") or []
        reason, held = str(given.get("reason") or "").strip(), await proposals()
        if not approve and not reject:
            return "name what to approve or reject by its id"
        for one in [*approve, *reject]:
            item = held.get(core_id(str(one)))
            if item is None:
                waiting = [i for i, x in held.items() if x["state"] == "proposed"]
                return f"nothing proposed is {one}; what waits: {', '.join(waiting) or 'nothing'}"
            if one in approve and item["state"] != "proposed":
                return f"{one} is {item['state']}: only what waits is approved"
            if one in approve and item.get("label") == AFTER_SEEING and not reason:
                return f"{one} was {AFTER_SEEING}: reason says why it is right whatever it showed"
        return None

    def of_theirs(record, one: str) -> bool:
        if any(f["id"] == core_id(one) for f in service.features(record)):
            return service.feature_waits(record, one)
        return service.researcher_approves(record, core_id(one))

    async def waits_for_them(arguments) -> bool:
        """Whether something here is the researcher's to decide: a change of meaning, and taking
        back one they approved."""
        given, held = dict(arguments or {}), await proposals()
        if any([held.get(core_id(i), {}).get("approved_by") == "researcher"
                for i in given.get("reject") or []]):  # fmt: skip
            return True
        return bool(await run(lambda r: any(of_theirs(r, i) for i in given.get("approve") or [])))

    async def card_of(item: dict[str, Any]) -> tuple[dict[str, Any], str]:
        """One change on the card: what it does, as a question where the owner of the data knows
        the answer, two cells before and after, and how much it changes; and the same in a line."""
        columns = ", ".join(item.get("columns") or [])
        why = str(item.get("reason") or "").strip() or NO_REASON
        if item.get("feature"):
            label = f"Add the column {item['name']}"
            shown = {"label": label, "column": columns, "reason": why}
            return shown, f"{label}, from {columns}. Why: {why}"
        seen = await run(lambda r: service.preview(r, item["id"]), heavy=True)
        pairs = await run(lambda r: service.examples(r, item["id"]))
        question = told.step_question(
            item, seen["rows_changed"], seen["rows_dropped"], dates=seen.get("dates")
        )
        label = STEP_WORDS.get(str(item.get("kind")), str(item.get("kind") or ""))
        shown = {
            **({"examples": pairs} if pairs else {}),
            **({"question": question} if question else {}),
            "label": label,
            "column": columns,
            "reason": why,
            **{k: {"n": seen[k]} for k in ("rows_changed", "rows_dropped", "cells_changed")},
        }
        many = f"{seen['cells_changed']} values changed, {seen['rows_dropped']} rows removed"
        return shown, f"{label}: {columns or 'whole rows'} ({many}). Why: {why}"

    async def decision_card(
        approve: list[str] | None = None, reject: list[str] | None = None, reason: str = ""
    ) -> Result:
        held = await proposals()
        cards, lines = {}, []
        for one in dict.fromkeys([*(approve or []), *(reject or [])]):
            cards[one], line = await card_of(held[core_id(one)])
            lines.append(line)
        agreeing = (
            "Your uploaded file stays as it is. The next version of the table has these changes, "
            "and everything after works from it; any of them can be taken back. If you do not "
            "agree, the table stays as it is now."
            if approve
            else "The table goes back to what it was before these changes. If you do not agree, "
            "they stay."
        )
        title = "Make these changes to the data" if approve else "Take back these changes"
        shown = next(iter(cards.values())) if len(cards) == 1 else {"steps": cards}
        if approve and all(
            str(x.get("reviewer") or "agent:").startswith("agent:") for x in held.values()
        ):  # until they have decided one: once is enough
            shown = {**shown, "try_first": PLAN.to_try("diagnose")}
            lines.append(shown["try_first"])
        return card(context, agreeing, title, lines, **shown)

    @tool(
        reads_outcome=False,
        changes_data="value",
        decision=True,
        title="Decide the proposed changes",
        preview=decision_card,
        waits=waits_for_them,
        refuses=undecidable,
    )
    async def data_decide(
        approve: list[str] | None = None, reject: list[str] | None = None, reason: str = ""
    ) -> Result:
        """Approve or reject proposed steps and new columns by id, or take back an approved one
        on a measurement or a fact that came after it.
        What is the researcher's goes to them on one card, so put everything that waits in one
        call: ``why`` names each change in a few of their words, with what its columns hold, and
        says it takes the place of a version already handed on. If they decline it all, ask which
        one they would change. Yours to decide alone: withdrawing your own
        step that proved wrong. ``reason``: why you reject, or why a step proposed after the outcome
        was seen is right whatever it showed."""
        held = await proposals()
        # one card, one decision: what stood on a card the researcher approved is theirs
        theirs = await waits_for_them({"approve": approve, "reject": reject})
        who, out = (reviewer if theirs else by), {"approved": [], "rejected": [], "left_out": {}}
        refs = []
        for one in dict.fromkeys(approve or []):
            item = held.get(core_id(one)) or {}
            if item.get("state") == "rejected":  # the researcher left it out on the card
                out["left_out"][one] = item.get("review_reason") or ""
                continue
            try:
                if item.get("feature"):
                    await run(lambda r, i=one: service.approve_feature(r, i, who, reason or None))
                else:
                    await apply_step(core_id(one), reason, by_agent=not theirs)
            except Refused as error:
                out.setdefault("refused", {})[one] = error.reason
                continue
            out["approved"].append(one)
            refs.append(ref("feature" if item.get("feature") else "step", one))
        for one in dict.fromkeys(reject or []):
            feature = (held.get(core_id(one)) or {}).get("feature")
            refuse = service.reject_feature if feature else service.reject
            try:
                await run(lambda r, i=core_id(one), f=refuse: f(r, i, who, reason))
            except Refused as error:
                out.setdefault("refused", {})[one] = error.reason
                continue
            out["rejected"].append(one)
        out = {k: v for k, v in out.items() if v}
        if not {"approved", "rejected", "left_out"} & set(out):
            raise Refused("; ".join(f"{k}: {v}" for k, v in out["refused"].items()))
        return open_result(context, {**out, **await still_text(), "next": READ_AGAIN}, refs=refs)

    # ---- the seal and the verification ----------------------------------------------------------

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        title="Keep some rows aside for one final check",
        # the agent decides the seal: code checks it all the same (a unit kept whole, the order
        # of time, no look at the outcome before it)
        waits=lambda _params: False,
    )
    async def data_seal(
        method: Literal["none", "random", "by_group", "by_time", "tail_by_order"],
        fraction: float | None = None,
        columns: list[str] | None = None,
        together: bool = False,
        reason: str = "",
    ) -> Result:
        """Keep rows aside to confirm on, before anything reads the outcome: a pattern found and
        confirmed on the same rows is confirmed by nothing. Whether and how many is your choice,
        from the question and the size of the data, with ``reason``; not a question to the
        researcher, though one who says they want it otherwise is followed. What only they can say
        comes first: the outcome, and when their question compares, the smallest difference that
        would change what they do (data_settle_context, ``size_that_matters``). When study_record
        gives a ``split_in_use``, take that one unless the question needs another: other rows would
        be ones another study already read. by_group
        with the group columns when rows repeat a unit; tail_by_order (order column, or none for
        the file's order) or by_time (time column) when a source says the rows follow time, since
        a random draw mixes the periods (columns that change along the file may only be a sort);
        none keeps no row aside, and every claim stays exploratory: for a table no share of which
        can find the size that matters, or where nothing is decided by a comparison. ``fraction``:
        the share kept aside: half when two groups are compared (none when not
        even half finds the size that matters), else the smallest that finds that
        size (the work left in the phase says what each share finds). Always give it: left out, it
        is the Workspace's own, which knows nothing of the question.
        ``together``, for several group columns: true only when one of them
        says nothing alone (pupil 3 of one school is not pupil 3 of the next) and a source or the
        researcher says so; false when each may make rows alike by itself (machines that share a
        processor or a card), which gives the wider, safer range. It
        can be changed until the outcome is first read."""

        def sealing(r):
            done = service.seal(r, method, fraction, list(columns or []), together)
            now = service.cleaning(r).limitations()
            return done, [x.text for x in now if done["seal"]["id"] in x.based_on]

        done, limits = await run(sealing, heavy=True)
        sealed = done["seal"]
        return open_result(
            context,
            {
                "seal": sealed["id"], "method": method, "reason": reason,
                "exploration_rows": sealed["exploration_rows"],
                "confirmation_rows": sealed["confirmation_rows"],
                "sandbox": STARTS_AGAIN,
                **({"limitations": limits} if limits else {}),
            },
            refs=[ref("seal", sealed["id"])],
        )  # fmt: skip

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Verify the clean version",
    )
    async def data_verify() -> Result:
        """Check the clean version by code: that it can be made again from the file, and what it
        still holds. What does not hold comes back with what was found: treat an error, and tell
        the researcher the rest as the limitation it is. For a table prepared for others to use,
        where the study ends, it also starts the one independent review (about three
        minutes); elsewhere ``critique`` says why none starts."""
        from management.workspace.data import critic, reading  # they import this module

        result = await run(lambda r: service.verify(r, None), heavy=True)
        found = {f["id"]: f for f in await run(service.findings)}

        def untreated(c) -> list[str]:
            """Each finding that keeps the condition open, and what closes it."""
            ways = (
                ("errors_unfixed", "an error no step mends"),
                ("not_rechecked", "a step says it answers this, and no check can confirm it"),
            )
            return [
                f"; {i}, {found[i]['check']} on {', '.join(found[i]['columns'])}: {why}; keep it "
                "as a limitation, with the reason, if it stays"
                if i in found else "; one that reads the outcome, told once the outcome is opened"
                for key, why in ways for i in c.get(key) or []
            ]  # fmt: skip

        not_met = [
            f"{NAMES[c['name']]}: not met"
            + "".join(untreated(c))
            + "".join(f"; {x['id']}, {x['check']} on {', '.join(x['columns'])}"
                      for x in c.get("new_unhandled") or [])
            + (f"; {c['error']}" if c.get("error") else "")
            for c in result["conditions"] if not c["holds"]
        ]  # fmt: skip
        waits = await critic.begin(context.app_state, context.workspace_id, context.user_id)
        if await run(PLAN.current) == "verify":  # the report reads the analyses next: made now
            async with study_reads(context.app_state, context.workspace_id) as db:
                workspace = await db.get(Workspace, context.workspace_id)
            await reading.gathered(context.app_state, workspace, actor, wait=0, withheld=True)
        return open_result(
            context,
            {
                "clean": result["clean"],
                "not_met": not_met,
                "limitations": [str(x.get("text") or x) if isinstance(x, dict) else str(x)
                                for x in result["limitations"]],
                **await still_text(),
                "critique": waits or "running",
            },
            refs=[ref("verification", result["id"])],
        )  # fmt: skip

    # ---- the patterns --------------------------------------------------------------------------

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Record a pattern",
    )
    async def data_pattern(
        record: PatternRecord | None = None,
        pattern_id: str | None = None,
        p_values_run: str | None = None,
        assess: Assessment | None = None,
    ) -> Result:
        """Record a pattern your code found, and what it is worth: the next stage builds its
        questions on these. One about the outcome also says how you tried to break it, by the other
        explanation that fits best; one that falls is a result too. Recording the same run and
        columns again updates it. ``p_values_run``: a run whose last line is {"tests": [{"column":
        ..., "p_value": ...}]}, when the pattern's own run gave none: code corrects over every test
        since the seal. ``pattern_id``, in place of ``record``: one recorded before, or a new
        column to correct. ``refused`` names what failed beside what was saved."""
        if record is None and pattern_id is None:
            raise Refused("give record for a new pattern, or the pattern_id of one recorded")
        if record is not None and pattern_id is not None:
            raise Refused(
                "give record or pattern_id, not both: record alone, with the same run and columns, "
                "updates the pattern they made; pattern_id corrects or assesses it as it is"
            )
        out: dict[str, Any] = {"id": pattern_id}
        failed: dict[str, str] = {}
        if record is not None:
            given = record.model_dump(exclude={"run_id", "challenge_run_id"})
            made = await run(
                lambda r: service.add_pattern(
                    r, proposer(), run=record.run_id, challenge_run=record.challenge_run_id, **given
                )
            )
            pattern_id = made["id"]
            out = {"id": pattern_id, "claim": made["claim_label"], **made["attempts"]}
            if made["reads_outcome"]:
                out["next"] = AFTER_TEST.get(made["stands"], UNTESTED)
            elif assess is None:
                out["next"] = UNTIED
            if made["challenge_run"] is None and (
                record.challenge or record.challenge_run_id or record.stands
            ):
                out["not_kept"] = (
                    "the challenge: it needs the other explanation with what came out, its run "
                    "and what is left of the pattern. The pattern counts as not challenged"
                )
        kind = "pattern"
        if p_values_run:
            try:
                made = await run(lambda r: service.correct(r, pattern_id, p_values_run))
                kind = "feature" if made["type"] == "Feature" else "pattern"
                out |= {"claim": made["claim_label"], "correction": made["correction"]}
            except Refused as error:
                failed["correction"] = error.reason
        if assess is not None:
            try:
                made = await run(
                    lambda r: service.assess_pattern(
                        r, pattern_id, assess.status, assess.reason, assess.evidence,
                        assess.duplicate_of,
                    )
                )  # fmt: skip
                out["status"] = made["status"]
            except Refused as error:
                failed["assessment"] = error.reason
        if failed and not {"claim", "status"} & set(out):  # nothing of the call was saved
            raise Refused("; ".join(f"{k}: {v}" for k, v in failed.items()))
        if failed:
            out["refused"] = failed
        return open_result(context, out, refs=[ref(kind, pattern_id)])

    def mined(made: dict[str, Any]) -> Result:
        """A mining result as cells: each group, rule or component under a label of its own;
        everything else of it stays in the run, for the pattern that names it."""
        method, rows = made["method"], made["rows_used"]
        words: list[str] = []

        def key(where: dict[str, str]) -> str:
            text = " & ".join(f"{c}={v}" for c, v in where.items())
            words.extend([text, *where, *where.values()])
            return text

        run_id = data_id(made["run"], context.workspace_id, floor)
        words.append(run_id)
        out: dict[str, Any] = {"rows": {"n": rows}, "run": {"n": rows, "label": run_id}}
        if method == "clusters":
            out["structure"] = {
                "n": rows, "statistic": made["silhouette"], "p_value": made["null_p"],
                "label": "structure" if made["structure"] else "no structure",
            }  # fmt: skip
            for c in made["clusters"]:
                name = f"cluster {c['cluster']}"
                words.append(name)
                out.setdefault("clusters", {})[name] = {
                    "n": c["rows"], "estimate": c["stability"],
                    "label": "stable" if c["stable"] else "unstable",
                }  # fmt: skip
                out.setdefault("profiles", {})[name] = {
                    col: {"n": c["rows"], "mean": z} for col, z in c["profile"].items()
                }
                words.extend(c["profile"])
        elif method == "components":
            out["retained"] = {"n": made["retained"]}
            for c in made["components"]:
                name = f"component {c['component']}"
                words.append(name)
                out.setdefault("components", {})[name] = {
                    "n": rows, "share": c["variance_share"], "estimate": c["eigenvalue"],
                    "statistic": c["null_95"],
                }  # fmt: skip
                out.setdefault("loadings", {})[name] = {
                    col: {"n": rows, "estimate": v} for col, v in c["loadings"].items()
                }
                words.extend(c["loadings"])
        elif method == "rules":
            out["tested"], out["found"] = {"n": made["tests"]}, {"n": made["found"]}
            out["rules"] = {
                f"{key(r['if'])} -> {key(r['then'])}": {
                    "n": r["rows"], "share": r["support"], "proportion": r["confidence"],
                    "estimate": r["lift"], "p_value": r["p_adjusted"],
                }
                for r in made["rules"]
            }  # fmt: skip
            words.extend(out["rules"])
        else:
            rate = "mean" if made["outcome_kind"] == "numeric" else "rate"
            out["whole"] = {"n": rows, rate: made["whole"]}
            out["tested"], out["found"] = {"n": made["tests"]}, {"n": made["found"]}
            out["subgroups"] = {
                key(g["where"]): {
                    "n": g["rows"], rate: g[rate], "estimate": g["wracc"],
                    "p_value": g["p_adjusted"],
                }
                for g in made["subgroups"]
            }  # fmt: skip
        return Result(out, refs=[ref("run", made["run"])], words=words)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["rows", "run", "structure", "no structure", "clusters", "profiles", "stable",
               "unstable", "retained", "components", "loadings", "tested", "found", "rules",
               "numbers"],
        title="Look for patterns among the columns",
    )  # fmt: skip
    async def data_mine(
        method: Literal["clusters", "components", "rules", "code"],
        columns: list[str] | None = None,
        code: str = "",
        null: Literal["shuffle_columns", "gaussian"] = "shuffle_columns",
        larger: bool = True,
    ) -> Result:
        """Look for structure in the clean exploration rows without their outcome, judged against
        data that has none (Skill exploring-and-mining). clusters: k-means against one cloud, with
        each group's stability, to record beside it. components: PCA against chance.
        rules: between levels of two columns, corrected over all. code: any other method, as
        ``mine(df)`` returning a dict of the numbers the pattern rests on; it is run on tables with
        no structure and on bootstrap resamples. For it, ``null`` is what your claim denies:
        shuffle_columns breaks every relation between columns, gaussian keeps them in one cloud (for
        groups); ``larger``: whether the claim is a number above chance. No structure is a
        result."""
        if method != "code":
            return mined(await run(lambda r: service.mine(r, method, list(columns or []))))
        made = await run(lambda r: service.check_pattern(r, code, null, larger))
        run_id = data_id(made["run"], context.workspace_id, floor)
        numbers = {
            name: {
                "n": made["rows"], "estimate": v["observed"], "mean": v["null_mean"],
                "statistic": v["null_bar"], "p_value": v["null_p"], "ci_low": v["ci_low"],
                "ci_high": v["ci_high"], "share": v["stable"],
            }
            for name, v in made["numbers"].items()
        }  # fmt: skip
        return Result(
            {"run": {"n": made["rows"], "label": run_id}, "numbers": numbers},
            refs=[ref("run", made["run"])],
            words=[run_id, *numbers],
        )

    # ---- the outcome ---------------------------------------------------------------------------

    async def outcome_shows() -> bool:
        """Whether the values of the outcome may reach the model."""
        if context.scope != OPEN:
            return False
        return await run(lambda r: service.cleaning(r).outcome not in service.concealed(r))

    async def chart_of(look: OutcomeChart) -> Result:
        if look.prediction.strip() and not await answered(
            context.app_state, context.workspace_id, look.prediction
        ):
            raise Refused(
                "a prediction is the researcher's answer word for word: copy it, or leave it out"
            )
        view = await run(
            lambda r: service.outcome(r, look.expected, look.prediction, allow_unsealed=True)
        )
        chart = await context.create_object(
            object_kind="data.chart",
            data={"spec": view["item"]["spec"], "look": view["look"],
                  "prediction": view["prediction"]["id"]},
        )  # fmt: skip
        out: dict[str, Any] = {"above_noise": view["above_noise"]}
        if await outcome_shows():
            out["columns"] = view["item"]["spec"].get("data", {}).get("values")
        return open_result(context, out, refs=[chart, ref("look", view["look"])])

    async def range_of(look: OutcomeRange) -> Result:
        out = await run(lambda r: service.outcome_range(r, look.low, look.high)) or {}
        if not await outcome_shows():
            out = {k: v for k, v in out.items() if k == "column"}
        refs = []
        if look.low is not None or look.high is not None:
            cited = None if look.source is None else await cites.one(look.source)
            made = await run(
                lambda r: service.add_range(
                    r, column=out["column"], low=look.low, high=look.high, reason=look.reason,
                    source=range_source(cited, look.reason), evidence=[],
                )
            )  # fmt: skip
            out |= {"finding": made["id"], "outside": made["counts"]["n_outside"]}
            refs.append(ref("finding", made["id"]))
        if look.doubted:
            made = await run(lambda r: service.doubt(r, look.doubted, look.reason))
            refs += [ref("finding", f["id"]) for f in made]
        return open_result(context, out, refs=refs)

    @tool(
        reads_outcome=True,
        changes_data=False,
        decision=False,
        words=["rows", "run", "whole", "tested", "found", "subgroups"],
        title="Look at the outcome",
    )
    async def data_look_at_outcome(look: Look) -> Result:
        """Read the outcome with a method of the platform, on the exploration rows. Each call is
        one recorded look. Before the seal it reads every row: a later seal is then late, and every
        claim stays exploratory. How a column relates to the outcome is no reason to clean it; only
        a value the outcome itself cannot take is one (range, which gives its lowest and highest
        values, each with its rows: Skill codes-and-zeros for one that several rows share there).
        Your own tests read the outcome through data_load_outcome."""
        if isinstance(look, OutcomeChart):
            return await chart_of(look)
        if isinstance(look, Subgroups):
            return mined(
                await run(lambda r: service.mine(r, "subgroups", look.columns, allow_unsealed=True))
            )
        if isinstance(look, LabelIssues):
            found, rows = await run(service.label_issues)
            out = {"finding": found["id"], **found["counts"]}
            if await outcome_shows():
                out |= {"rows": rows[:LABELS_SHOWN], **found["statistics"]}
            return open_result(context, out, refs=[ref("finding", found["id"])])
        return await range_of(look)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Clean the data in several ways and compare",
    )
    async def data_multiverse() -> Result:
        """How far the main numbers move when each finding left open is treated the other reasonable
        way (no outcome read): what moves much is a limitation of every
        result on that column, whichever way you clean it."""
        made, hidden = await run(
            lambda r: (service.multiverse(r), service.concealed(r)), heavy=True
        )
        return open_result(
            context,
            {
                "combinations": made["combinations"],
                "computed": len(made["universes"]),
                "choices": [
                    {"finding": c["finding"], "options": list(c["options"])}
                    for c in made["choices"]
                ],
                "moves": [x for x in made["limitations"] if x.get("column") not in hidden],
            },
            refs=[ref("multiverse", made["id"])],
        )

    return [
        data_findings,
        data_propose,
        data_decide,
        data_seal,
        data_verify,
        data_pattern,
        data_mine,
        data_look_at_outcome,
        data_multiverse,
    ]
