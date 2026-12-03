"""Who a question is about: the labels a model may name, the rows code counts for them, and what a
population column does not change."""

from types import SimpleNamespace

import pytest
from logos_contract.actions import Level, PermissionPolicy, Presence, Preset
from logos_engine.answering import under_answer
from logos_engine.harness import Actor, bound_workspace
from logos_engine.harness.permissions import effective_level

from logos_dataset import handoff
from logos_dataset.tools.roles import CONFIRM_ROLES
from tests.fakes import ScriptedLLM, give_model
from tests.fixtures import pair
from tests.support import as_researcher, asks, call, meanings, prepared, put

EXPOSURE = {"label": "e", "kind": "exposure", "columns": ["RemoteWork"], "coverage": "exact"}
OUTCOME = {"label": "o", "kind": "outcome", "columns": ["JobSat"], "coverage": "exact"}
QUESTION = "How does the work setting relate to job satisfaction?"


def _who(*levels, column="Employment", coverage="exact", label="employed"):
    found = {"label": label, "kind": "population", "columns": [column], "coverage": coverage}
    return {**found, "levels": list(levels)} if levels else found


@pytest.fixture
def state(tmp_path):
    ctx, ws = prepared(tmp_path, validation=False)
    meanings(ws)
    return ctx, ws


def _map(ctx, ws, *requirements, question=QUESTION, exposure=EXPOSURE):
    asks(ws, question)
    return call(
        ctx,
        ws,
        "map_question",
        question=question,
        requirements=[exposure, OUTCOME, *requirements],
    )


def test_code_counts_the_table_and_the_population(state):
    ctx, ws = state
    frame = pair.primary_frame()
    employed = frame[frame["Employment"] == "Employed"]
    answer = _map(ctx, ws, _who("Employed"))
    assert ws.get("split")["n_rows"] == len(frame)
    complete = int((employed["RemoteWork"].ne("") & employed["JobSat"].ne("")).sum())
    assert answer["population"] == [
        {
            "requirement": "employed",
            "column": "Employment",
            "levels": ["Employed"],
            "rows": len(employed),
            "complete": complete,
            "of_rows": len(frame),
        }
    ]
    with bound_workspace(ws):
        row = next(r for r in handoff.build_snapshot(ws).question_map if r["kind"] == "population")
    assert (row["levels"], row["n_population"], row["n_population_complete"]) == (
        ["Employed"],
        len(employed),
        complete,
    )
    assert row["n_table"] == len(frame)


PEOPLE = "How does the work setting relate to job satisfaction among employed people?"


def _facts(ws):
    from logos_dataset.population import population_facts

    return population_facts(ws)


def test_accepting_the_stage_confirms_what_the_question_showed_and_nothing_else(state):
    from logos_dataset.tools.fitness import accepted_at_the_end

    ctx, ws = state
    _map(ctx, ws, _who("Employed"), _covariate(), question=PEOPLE)
    by_kind = {r["kind"]: r["coverage_by"] for r in ws.get("question_map")}
    assert set(by_kind.values()) == {"agent"}  # control: the map alone confirms nothing
    with bound_workspace(ws), under_answer("gate:accept"):
        accepted_at_the_end(ws)
    after = {r["kind"]: r["coverage_by"] for r in ws.get("question_map")}
    assert after["population"] == after["exposure"] == after["outcome"] == "researcher"
    assert after["covariate"] == by_kind["covariate"]


def _covariate():
    return {"label": "c", "kind": "covariate", "columns": ["Pay"], "coverage": "exact"}


NOTE = "Yes: RemoteWork is the exposure and JobSat is the outcome, that is right."


EARLIER = "Confirmed: RemoteWork is the exposure, JobSat the outcome."


def _typed(ctx, ws, said):
    ctx.revision = SimpleNamespace(notes=[NOTE])
    with under_answer("gate:note"):
        ws.put("researcher_notes", {"notes": [EARLIER, NOTE]}, Actor.user)
    return call(ctx, ws, "confirm_roles", said=said)


@pytest.mark.parametrize(
    ("said", "stored"),
    [
        ("RemoteWork is the exposure and JobSat is the outcome", True),
        ("RemoteWork is the exposure, JobSat the outcome", True),  # in an earlier note only
        ("RemoteWork is the exposure and JobSat is the outcome, I swear", False),  # not in the note
        ("RemoteWork is the exposure", False),  # control: in the note, names only one of the pair
        ("JobSat is the outcome", False),  # control: the other half alone
    ],
)
def test_a_typed_confirmation_is_the_researchers_only_when_it_is_theirs_and_names_the_pair(
    state, said, stored
):
    ctx, ws = state
    _map(ctx, ws)
    answer = _typed(ctx, ws, said)
    assert ("error" not in answer) is stored
    by_kind = {r["kind"]: r["coverage_by"] for r in ws.get("question_map")}
    assert (by_kind["exposure"] == by_kind["outcome"] == "researcher") is stored


GATE_NOTE = (
    "Em thấy phần nguồn đã đúng, nhưng còn mấy chỗ. (1) Em đã xác nhận paid là phơi nhiễm (học "
    "thêm có trả phí) và G3 là kết quả (điểm cuối kỳ) ở các ghi chú trước, mà phiếu vẫn ghi 'bạn "
    "chưa xác nhận điều này'; xin ghi là đã xác nhận."
)
GATE_SAID = (
    "Em đã xác nhận paid là phơi nhiễm (học thêm có trả phí) và G3 là kết quả (điểm cuối kỳ)"
)


@pytest.mark.parametrize(
    ("sentence", "confirms", "stored"),
    [
        (GATE_SAID, True, True),
        (GATE_SAID, False, False),  # control: a note the model does not read as a yes
        ("Em đã xác nhận paid là phơi nhiễm (học thêm có trả phí)", True, False),  # one only
        ("Em xác nhận paid là phơi nhiễm và G3 là kết quả, em thề", True, False),  # invented
    ],
)
def test_a_note_read_by_code_confirms_the_pair_only_when_it_is_theirs_and_names_it(
    state, sentence, confirms, stored
):
    from logos_dataset.tools.roles import read_note

    ctx, ws = state
    asks(ws, QUESTION)
    call(
        ctx,
        ws,
        "map_question",
        question=QUESTION,
        requirements=[{**EXPOSURE, "label": "paid"}, {**OUTCOME, "label": "G3"}],
    )
    give_model(ctx, ScriptedLLM(roles_note=lambda c: {"sentence": sentence, "confirms": confirms}))
    assert read_note(ctx, ws, GATE_NOTE) is stored
    by_kind = {r["kind"]: r["coverage_by"] for r in ws.get("question_map")}
    assert (by_kind["exposure"] == by_kind["outcome"] == "researcher") is stored


@pytest.mark.parametrize(
    ("preset", "asked"),
    [
        (Preset.co_work, Level.must_ask),
        (Preset.milestones, Level.do_then_review),
        (Preset.autopilot, Level.auto),
    ],
)
def test_the_roles_are_asked_at_co_work_and_reviewed_at_milestones(preset, asked):
    policy = PermissionPolicy(presets={"dataset": preset}, presence=Presence.present)
    assert effective_level(CONFIRM_ROLES, policy, "dataset") is asked


def test_approving_the_outcome_confirms_the_outcome_and_the_exposure_of_the_map(state):
    ctx, ws = state
    _map(ctx, ws)
    call(ctx, ws, "define_outcome", column="JobSat", question_id=None)
    by_kind = {r["kind"]: r["coverage_by"] for r in ws.get("question_map")}
    assert (by_kind["outcome"], by_kind["exposure"]) == ("agent", "agent")  # control
    with as_researcher():
        call(ctx, ws, "define_outcome", column="JobSat", question_id=None)
    by_kind = {r["kind"]: r["coverage_by"] for r in ws.get("question_map")}
    assert (by_kind["outcome"], by_kind["exposure"]) == ("researcher", "researcher")


def test_an_answer_that_is_not_the_researchers_leaves_the_exposure_unconfirmed(state):
    ctx, ws = state
    _map(ctx, ws)
    assert call(ctx, ws, "confirm_roles")["confirmed"] is False
    assert {r["coverage_by"] for r in ws.get("question_map")} == {"agent"}
    with as_researcher():
        call(ctx, ws, "confirm_roles")  # control: the researcher's approval confirms it
        again = call(ctx, ws, "confirm_roles")
    by_kind = {r["kind"]: r["coverage_by"] for r in ws.get("question_map")}
    # the outcome is the question of define_outcome, so this one never asks it a second time
    assert (by_kind["exposure"], by_kind["outcome"]) == ("researcher", "agent")
    assert "error" in again  # nothing is left to ask: no repeat


def _counted(tmp_path, frame):
    tmp_path.mkdir()
    ctx, ws = prepared(tmp_path, validation=False, primary=frame.to_csv(index=False).encode())
    meanings(ws)
    _map(ctx, ws, _who("Employed"), question=PEOPLE)
    return _facts(ws), ws.get("pair_complete")["population"], ws.get("split")["n_complete"]


@pytest.mark.parametrize(
    ("levels", "stored"),
    [
        (["Employed", "Not employed"], False),  # every observed level restricts no row
        (["Employed"], True),  # control: a strict subset of the levels is accepted
    ],
)
def test_a_population_that_lists_every_level_of_its_column_is_refused(state, levels, stored):
    ctx, ws = state
    answer = _map(ctx, ws, _who(*levels, coverage="proxy"), question=PEOPLE)
    assert ("error" not in answer) is stored
    kinds = [r["kind"] for r in ws.get("question_map") or []]
    assert ("population" in kinds) is stored


@pytest.mark.parametrize(
    ("question_id", "refused"),
    [
        (None, False),  # the question is the hypothesis stage's to form: none is asked for
        ("Q1", False),  # a proposed question may still be named
        ("Q9", True),  # control: a question nobody proposed is refused
    ],
)
def test_a_run_that_explores_needs_no_chosen_question_for_its_outcome(state, question_id, refused):
    from logos_engine.harness.rules import violations  # noqa: PLC0415

    from logos_dataset.tools.question import OUTCOME_RULES, _Outcome, _question_chosen  # noqa: PLC0415

    ctx, ws = state
    put(ws, "intent", {**ws.get("intent"), "exploring": True})
    put(ws, "questions", {"questions": [{"id": "Q1", "text": "t", "variables": ["JobSat"]}]})
    broken = [
        rule.check for rule, _ in violations(OUTCOME_RULES, _Outcome(ws, "JobSat", question_id))
    ]
    assert (_question_chosen in broken) is refused
