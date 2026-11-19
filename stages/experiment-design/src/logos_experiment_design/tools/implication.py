"""What the exploration rows say of the roles of the third columns (``logos_engine.refute``), in
the design stage.

``check`` runs when the agent states the role of a column in parts (``set_adjustment``): for each
pair of the hypothesis it tests what the role in force of each of those columns implies, against
the columns placed before the exposure, and a role the rows do not fit is contested with the
numbers. ``test_implication`` is the agent's own test on the same rows; its result is shown beside
the role it is about and contests nothing. The object ``implication_tests`` holds every result."""

from __future__ import annotations

from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType
from logos_contract.handoff_decisions import COVARIATE_ROLE, in_force, role_subject
from logos_engine import Tool, decisions, refute
from logos_engine.context import RunContext, StepError
from logos_engine.harness import Actor, HarnessTool, Workspace, current_workspace
from pydantic import BaseModel, Field

from logos_experiment_design import ledger, releases
from logos_experiment_design.workspace import hypothesis_of, limits_of, split_of, variables_of

OBJECT = "implication_tests"
TEST_IMPLICATION = ActionType(
    name="experiment_design.test_implication", group=ActionGroup.read_compute
)
#: The fewest complete rows a test reads.
MIN_ROWS = 30


def _base(ws: Workspace) -> dict[str, Any] | None:
    """The rows of every test, the exploration part alone; None when the run has none."""
    rows = releases.rows_arg(ws)
    if rows is None or not (split_of(ws).get("fractions") or {}).get("exploration"):
        return None
    return {"rows": {**rows, "parts": ["exploration"]}, "min_rows": MIN_ROWS}


def _ask(ctx: RunContext, ws: Workspace) -> refute.Ask:
    def ask(argses: list[dict[str, Any]]) -> list[dict[str, Any]] | str:
        try:
            return releases.ask(ctx, ws, argses, op=refute.OP)[1]  # type: ignore[arg-type]
        except StepError as exc:
            return str(exc)

    return ask


def _store(ws: Workspace, found: list[Any], kind: str) -> None:
    held = dict(ws.get(OBJECT) or {})
    entries = dict(held.get(kind) or {})
    for f in found:
        entries[f.id] = f.model_dump(mode="json")
    ws.put(OBJECT, {**held, kind: entries}, Actor.code)


def check(ctx: RunContext, ws: Workspace, hypothesis: dict[str, Any], columns: list[str]) -> None:
    """Test what the role in force of each of ``columns`` implies for each pair of
    ``hypothesis`` (see the module). A read that cannot be made is kept as its reason."""
    base = _base(ws)
    if base is None or not columns:
        return
    table = list(variables_of(ws))
    level = float(limits_of(ws).implication_level)
    done = (ws.get(OBJECT) or {}).get("derived") or {}
    for exposure in hypothesis.get("exposure") or []:
        for outcome in hypothesis.get("outcome") or []:
            records = ledger.records(ws)
            implied = refute.implications(records, exposure, outcome, columns)
            todo = [
                c
                for c, i in implied.items()
                if f"{ledger.STAGE}:{i}:{role_subject(exposure, outcome, c)}" not in done
            ]
            if not todo:
                continue
            found = refute.run_pair(
                records,
                _ask(ctx, ws),
                exposure,
                outcome,
                table,
                base,
                level,
                ledger.STAGE,
                todo,
                float(limits_of(ws).implication_power),
            )
            if isinstance(found, str):
                held = dict(ws.get(OBJECT) or {})
                failed = {role_subject(exposure, outcome, c): found for c in todo}
                ws.put(
                    OBJECT,
                    {**held, "failed": {**(held.get("failed") or {}), **failed}},
                    Actor.code,
                )
                continue
            settled = refute.settle(records, found, exposure, outcome, ledger.STAGE)
            if settled != records:
                ws.put(decisions.OBJECT, [r.model_dump(mode="json") for r in settled], Actor.code)
            _store(ws, found, "derived")


class TestArgs(BaseModel):
    hypothesis_id: str
    column: str = Field(description="The third column whose role the test is about.")
    related_to: list[str] = Field(
        min_length=1,
        description="The columns the third column is tested against, each on its own (Holm "
        "over them).",
    )
    given: list[str] = Field(
        default_factory=list,
        description="The columns both sides are adjusted for: for example the exposure and the "
        "outcome, to test what a collider or a common cause implies.",
    )
    expect: Literal["related", "unrelated"] = Field(
        description="What the role you argue implies for this test."
    )
    why: str = Field(
        min_length=10, description="In one sentence, what the role implies and why it tests it."
    )


def _test(ctx: RunContext, args: TestArgs) -> dict[str, Any]:
    ws = current_workspace()
    hypothesis = hypothesis_of(ws, args.hypothesis_id)
    if hypothesis is None:
        return {"error": f"no hypothesis {args.hypothesis_id}"}
    base = _base(ws)
    if base is None:
        return {"error": "the run has no exploration rows to test on"}
    named = {args.column, *args.related_to, *args.given}
    if missing := sorted(named - set(variables_of(ws))):
        return {"error": f"no column of the table: {', '.join(missing)}"}
    found = refute.chosen(
        _ask(ctx, ws),
        args.column,
        args.related_to,
        args.given,
        args.expect,
        args.why,
        base,
        float(limits_of(ws).implication_level),
        ledger.STAGE,
    )
    if isinstance(found, str):
        return {"error": f"the test could not be read: {found}"}
    _store(ws, [found], "chosen")
    if found.fits is False:
        held = ledger.records(ws)
        for e in hypothesis.get("exposure") or []:
            for o in hypothesis.get("outcome") or []:
                role = in_force(held, COVARIATE_ROLE, role_subject(e, o, args.column))
                if role is not None:
                    # shown beside the role it is about, whose status it does not change
                    held = decisions.attach_refutation(held, role.id, found)
        ws.put(decisions.OBJECT, [r.model_dump(mode="json") for r in held], Actor.code)
    return {"result": found.model_dump(mode="json")}


def implication_tools() -> list[HarnessTool]:
    test = Tool(
        "test_implication",
        "Test on the exploration rows whether a third column is related to other columns given "
        "a set of columns: a least-squares F test per column it is tested against, Holm over "
        "them. Use it to check what the role you argue for a column implies, for example that "
        "a common cause fixed before the exposure is related, given the exposure and the "
        "outcome, to another early cause of the outcome, or that a collider is not. Code also "
        "runs the tests it derives from the parts you state in set_adjustment; a role whose "
        "test fails is contested. A test you choose is shown beside the role and contests "
        "nothing; a fit confirms nothing. It reads no confirmation row.",
        TestArgs,
        _test,
        mutates=True,
    )
    return [HarnessTool(test, TEST_IMPLICATION.name)]
