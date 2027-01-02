"""What a person said about when a column was measured and the size that matters reaches the plan
from any Workspace, and no assistant writes over it. The words are those of a live run
(``real_runs/what_the_person_said.json``); the table is a small one, so ``age`` stands for a trait
the stone had and ``y2`` for a column the person says came after."""

import json
from pathlib import Path
from uuid import UUID

from logos_design import inputs
from logos_design.model import DataFacts, Exposure
from logos_design.parts import same_unit
from logos_question.hypothesis_candidates import CandidateInput
from logos_question.objects import Sesoi
from sqlalchemy import select

from management.workspace import settled
from management.workspace.design import intake
from management.workspace.models import StudyRecord, Workspace
from management.workspace.question.agent import Settled, question_toolkit
from management.workspace.record import Actor, append_record, study_writes
from management.workspace.statements import state
from management.workspace.turns import WorkspaceContext, read_input_tool
from tests.helpers.harness import Harness
from tests.integration.workspace.helpers import quiet, records
from tests.integration.workspace.test_workspace_runs import _designed_from_handoff

RUNS = Path(__file__).parents[2] / "fixtures/real_runs"
LATE = "How we typed it in afterwards says nothing of the stone: that came after the sale."


async def test_what_the_person_said_reaches_the_plan_and_no_assistant_writes_over_it(
    harness: Harness,
):
    said, back = (
        {r["seq"]: r for r in json.loads((RUNS / f).read_text(encoding="utf-8"))["records"]}
        for f in ("what_the_person_said.json", "answer_set_back.json")
    )
    async with harness.client() as client:
        made = await _designed_from_handoff(harness, client)
        await quiet(harness)
    project, data = UUID(made.s.project["id"]), UUID(made.data_ws["id"])
    question = UUID(made.question_url.split("/")[-2])
    async with study_writes(harness.app.state, data) as db:
        user = await db.scalar(
            select(StudyRecord.actor_user_id).where(StudyRecord.actor_user_id.is_not(None))
        )
        at = {
            n: (await append_record(
                db, data, kind=said[n]["kind"], payload=said[n]["payload"],
                actor_kind="assistant", actor_user_id=user, actor_label="test",
            )).seq
            for n in (104, 119, 593)
        }  # fmt: skip
        late = await append_record(
            db, data, kind="ask.resolved", payload={"question": "And y2?", "answer": LATE},
            actor_kind="user", actor_user_id=user,
        )  # fmt: skip
    context = WorkspaceContext(
        app_state=harness.app.state, workspace_id=question, study_id=project, kind="question",
        user_id=user, role="assistant", model="test",
    )  # fmt: skip
    # the name of a record is the one the settled lines show
    (line,) = [x for x in settled.lines(await records(harness, str(data)), kind="data")
               if "Filming a stone costs me" in x]  # fmt: skip
    assert line.startswith(f"record:data:{at[119]}: ")
    tools = {spec.name: spec.fn for spec in question_toolkit(context)}
    told = await tools["question_settle"]([
        Settled(stop="timing", subject="age", choice="before_groups", rests_on="researcher",
                because="", ref=f"record:data:{at[593]}", quote="copied beside it"),
        Settled(stop="timing", subject="y2", choice="after_outcome", rests_on="researcher",
                because="", ref=f"record:data:{late.seq}"),
        Settled(stop="sesoi", choice="250", rests_on="researcher", ref=f"record:data:{at[119]}",
                because="", size=Sesoi(value=250, metric="US dollars per stone", source="Them")),
        # words of theirs name no record: this stays the assistant's guess
        Settled(stop="timing", subject="city", choice="after_outcome", rests_on="researcher",
                because="", ref="price"),
    ])  # fmt: skip
    assert [x["kept_as"] for x in told.data["settled"]] == ["said"] * 3 + ["assumed"]
    # the same name reads the words back and is something a new question may rest on
    read = await read_input_tool(context).fn(f"record:data:{late.seq}")
    assert read.data["said"] == LATE
    drafted = await tools["question_propose_hypothesis_candidates"](
        [CandidateInput(statement="Older stones cost more", refs=[f"record:data:{late.seq}"])]
    )
    assert [c["statement"] for c in drafted.data["candidates"]] == ["Older stones cost more"]
    # an assistant's later word, from any Workspace, replaces none of it
    async with study_writes(harness.app.state, data) as db:
        for subject, aspect, value in (
            ("age", "timing", None), ("y2", "timing", "before_groups"),
            ("income", "size_that_matters", {"amount": 1, "unit": "US dollars"}),
        ):  # fmt: skip
            await state(db, data, Actor("agent", user, "assistant:test"), subject, aspect, value)
        # carat in the run: the person approved "before" (280), the assistant set it back (420)
        for seq, who in ((280, Actor("user", user)), (420, Actor("agent", user, "assistant:test"))):
            p = back[seq]["payload"]
            (carat,) = [v for v in p["value"] if v["column"] == "carat"]
            moment = {"yes": "before_groups", "unknown": None}[carat["before"]]
            await state(db, data, who, "city", "timing", moment, because=p["why"])

    async with harness.factory() as db:
        home = await db.get(Workspace, UUID(made.design["id"]))
        fields = made.fields | {"data": {"unit": "one stone"}}
        fields["hypotheses"] = [
            made.fields["hypotheses"][0]
            | {"confounders": [{"name": n, "measured": True, "reason": "It may differ."}
                               for n in ("age", "y2")]}
        ]  # fmt: skip
        built = await intake.build_input(
            db, home, made.accepted["id"], made.snapshot["sha256"], fields
        )
        # a dictionary typed with the input changes no time the project knows
        typed = [{**c, "measured": "unknown", "timing": None}
                 for c in built.document["data"]["dictionary"]]  # fmt: skip
        again = await intake.build_input(
            db, home, made.accepted["id"], made.snapshot["sha256"],
            fields | {"data": {"unit": "one stone", "dictionary": typed}},
        )  # fmt: skip
        source = await db.get(Workspace, question)
        ((handed, version),) = [(i["object_id"], i["version"])
                                for i in made.accepted["decision"]["approved_items"]]  # fmt: skip
        shown = await settled.handed_on(db, source, [{"object_id": handed, "version": version}])
    held = {c["name"]: c for c in again.document["data"]["dictionary"]}
    # who approves the link reads each value beside the words it was read from
    (lines,) = [w["lines"] for w in shown if w["kind"] == "question"]
    assert any("y2: known only after" in x and LATE in x for x in lines)
    doc = inputs.DesignInput.model_validate(built.document)
    age, y2 = doc.data.column("age"), doc.data.column("y2")
    assert (age.measured, age.timing.status) == ("before_time_zero", "said")
    assert held["age"]["timing"]["value"] == "before_groups"
    city = doc.data.column("city")
    assert (city.timing.value, city.timing.status) == ("before_groups", "said")
    assert age.timing.words == said[593]["payload"]["said"]
    assert (y2.measured, y2.timing.words) == ("at_outcome", LATE)
    (h,) = doc.hypotheses
    assert (h.asked.sesoi, h.asked.sesoi_given_by) == (250, "researcher")
    assert h.asked.sesoi_source == said[119]["payload"]["answer"]
    # a size in another unit than the plan measures is a proposal, never a bare number
    outcome = doc.data.column(h.asked.outcome)
    assert not same_unit(h.asked.sesoi_unit, "mean_difference", outcome.unit)
    asks = inputs.question_of(doc, h.id)
    facts = DataFacts(handoff_schema_version="1", workspace_id="w", data_version_id="v1",
                      clean_version_id="v1", clean_sha256="a", rows=100, columns=[],
                      outcome=outcome.name, outcome_kind="continuous",
                      readiness="exploration", published=True)  # fmt: skip

    def start(one):
        given = doc.model_copy(update={"hypotheses": [one]})
        return intake.first_choices(asks, facts, given, one.id, agent=True)[0]

    h = h.model_copy(update={"summary_measure": None})
    assert start(h).sesoi is None
    # in the unit the column holds it is theirs from the plan's first version, in their own words
    # for the unit, before anyone names a measure; not for a slope, which is per step of an amount
    own = h.model_copy(update={"asked": h.asked.model_copy(update={"sesoi_as_recorded": True})})
    assert start(own).sesoi == 250
    slope = inputs.Contrast(kind="amount", text="More", exposure=Exposure(column="age"))
    assert start(own.model_copy(update={"contrast": slope})).sesoi is None
    # and the first choices of the plan start from it
    first, _ = inputs.prefilled(doc, h.id, [])
    answers = {v.column: (v.before, v.changed_by_exposure) for v in first.variables}
    assert answers["age"] == ("yes", "no") and answers["y2"][0] == "no"
