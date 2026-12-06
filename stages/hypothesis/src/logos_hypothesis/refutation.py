"""What the exploration rows say of the roles of the third columns (``logos_engine.refute``).

``check`` runs after the independent reading of the roles (``roles.challenge``): for each pair it
tests what the role in force of each third column implies, against the columns placed before the
exposure, and a role the rows do not fit is contested with the numbers. A column already tested
for the same implication is not tested again. Each read is logged with the scans, so the project
record counts it among the tests tried on the exploration rows.

``test_implication`` is the agent's own test on the same rows: which columns, given which, and
what it expects. Its result is shown beside the role it is about; it contests nothing.

The object ``implication_tests`` holds every result, by subject, for the agent and the report."""

from __future__ import annotations

from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType
from logos_contract.handoff_decisions import COVARIATE_ROLE, role_subject
from logos_engine import Tool, decisions, refute
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, Workspace, current_workspace
from pydantic import BaseModel, Field

from logos_hypothesis import exploration, ledger, roles, snapshot_view

OBJECT = "implication_tests"
TEST_IMPLICATION = ActionType(name="hypothesis.test_implication", group=ActionGroup.read_compute)


def _ask(ctx: RunContext, ws: Workspace) -> refute.Ask:
    def ask(argses: list[dict[str, Any]]) -> list[dict[str, Any]] | str:
        return exploration.logged_answers(ctx, ws, refute.OP, argses, exploration.IMPLICATION_CHECK)

    return ask


def _base(ws: Workspace, settings: Any) -> dict[str, Any] | None:
    """The rows (the exploration part alone) and the fewest rows of a test; None without
    exploration rows."""
    base = exploration.scan_base(ws, settings)
    return None if base is None else {"rows": base["rows"], "min_rows": base["min_rows"]}


def _store(ws: Workspace, found: list[Any], kind: str) -> None:
    with ws.exclusive():
        held = dict(ws.get(OBJECT) or {})
        entries = dict(held.get(kind) or {})
        for f in found:
            entries[f.id] = f.model_dump(mode="json")
        ws.put(OBJECT, {**held, kind: entries}, Actor.code)


def check(ctx: RunContext, ws: Workspace) -> None:
    """Test what the role in force of each third column implies, for each pair (see the
    module). A read that cannot be made is kept as the reason of each column it would test."""
    base = _base(ws, ctx.settings)
    if base is None:
        return
    table = list(snapshot_view.dictionary(ws.get("snapshot") or {}))
    level = float(ctx.settings.implication_level)
    done = (ws.get(OBJECT) or {}).get("derived") or {}
    for (exposure, outcome), columns in roles.columns_by_pair(ws).items():
        records = ledger.held(ws)
        todo = [
            c
            for c in columns
            if (implied := refute.implications(records, exposure, outcome, [c]).get(c))
            and f"{ledger.STAGE}:{implied}:{role_subject(exposure, outcome, c)}" not in done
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
            float(ctx.settings.implication_power),
        )
        if isinstance(found, str):
            failed = {role_subject(exposure, outcome, c): found for c in todo}
            with ws.exclusive():
                held = dict(ws.get(OBJECT) or {})
                ws.put(
                    OBJECT, {**held, "failed": {**(held.get("failed") or {}), **failed}}, Actor.code
                )
            continue
        settled = refute.settle(records, found, exposure, outcome, ledger.STAGE)
        if settled != records:
            ws.put(decisions.OBJECT, [r.model_dump(mode="json") for r in settled], Actor.code)
        _store(ws, found, "derived")


class TestArgs(BaseModel):
    exposure: str = Field(description="The exposure column of the pair the test is about.")
    outcome: str = Field(description="The outcome column of the pair the test is about.")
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
    base = _base(ws, ctx.settings)
    if base is None:
        return {"error": "the run has no exploration rows to test on"}
    table = set(snapshot_view.dictionary(ws.get("snapshot") or {}))
    named = {args.column, *args.related_to, *args.given}
    if missing := sorted(named - table):
        return {"error": f"no column of the dictionary: {', '.join(missing)}"}
    found = refute.chosen(
        _ask(ctx, ws),
        args.column,
        args.related_to,
        args.given,
        args.expect,
        args.why,
        base,
        float(ctx.settings.implication_level),
        ledger.STAGE,
    )
    if isinstance(found, str):
        return {"error": f"the test could not be read: {found}"}
    _store(ws, [found], "chosen")
    subject = role_subject(args.exposure, args.outcome, args.column)
    role = ledger.in_force(ledger.held(ws), COVARIATE_ROLE, subject)
    if found.fits is False and role is not None:
        # shown beside the role it is about, whose status it does not change
        with ws.exclusive():
            held = decisions.attach_refutation(ledger.held(ws), role.id, found)
            ws.put(decisions.OBJECT, [r.model_dump(mode="json") for r in held], Actor.code)
    return {"result": found.model_dump(mode="json")}


def tools() -> list[HarnessTool]:
    test = Tool(
        "test_implication",
        "Test on the exploration rows whether a third column is related to other columns given "
        "a set of columns: a least-squares F test per column it is tested against, Holm over "
        "them. Use it to check what the role you argue for a column implies, for example that "
        "a common cause fixed before the exposure is related, given the exposure and the "
        "outcome, to another early cause of the outcome, or that a collider is not. Code also "
        "runs the tests it derives from the parts you state; a role whose test fails is "
        "contested. A test you choose is shown beside the role and contests nothing; a fit "
        "confirms nothing. It reads no confirmation row.",
        TestArgs,
        _test,
        mutates=True,
    )
    return [HarnessTool(test, TEST_IMPLICATION.name)]


def agent_view(_ws: Workspace, value: dict[str, Any]) -> dict[str, Any]:
    """The results as the agent reads them: computations on the exploration rows alone."""
    return value
