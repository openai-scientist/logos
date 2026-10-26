"""The dataset engine end to end through the HTTP app and a FakePlatform."""

import asyncio
import hashlib
import json
from types import SimpleNamespace

import pytest
from logos_contract import PLATFORM_DATASET
from logos_contract.artifacts import (
    DATASET_BRIEF,
    DATASET_DATA_SUGGESTIONS,
    DataCard,
    DatasetBrief,
    DataSuggestions,
)
from logos_contract.artifacts.discovery import Candidates
from logos_engine import RunContext
from logos_engine.testing import EngineHarness

from logos_dataset.engine import build_spec
from logos_dataset.steps import describe, explore
from logos_dataset.steps import discover as discover_step
from logos_dataset.steps import suggest as suggest_step
from tests.fakes import BRIEF, ScriptedLLM, candidate, case_params, default_describe, manual
from tests.fakes_df import fake_df, table_events
from tests.fixtures import make


@pytest.fixture
def llm():
    return ScriptedLLM()


@pytest.fixture
async def harness(tmp_path, llm):
    async with EngineHarness(
        build_spec(),
        tmp_path / "runs",
        client_factory=llm,
        settings={"explore": False, "suggest": False},
    ) as h:
        yield h


def dataset_params(content: bytes, **extra) -> dict:
    return {
        **case_params(),
        "dataset": {
            "original_filename": "so.zip",
            "name": "SO survey",
            "description": "A survey of developers.",
            "dataset_version_id": "dv-1",
            "sha256": hashlib.sha256(content).hexdigest(),
            "size_bytes": len(content),
        },
        **extra,
    }


def published(h, schema_id: str) -> bytes:
    """The last upload of this schema: a gate uploads its drafts earlier."""
    return [c for m, c in h.platform.artifacts.values() if m.schema_id == schema_id][-1]


async def start(h, mode: str = "auto", **extra) -> tuple[str, bytes]:
    content = make.so_zip_bytes()
    ref = h.platform.add_input(PLATFORM_DATASET, content)
    inputs = {"artifacts": [ref], "params": dataset_params(content, **extra)}
    return await h.create(mode, inputs=inputs), content


async def run_zip(h, **extra) -> bytes:
    run_id, content = await start(h, "auto", **extra)
    await h.wait_phase(run_id, "published")
    await h.wait_delivered(run_id)
    return content


async def next_gate(h, run_id: str, after: str | None = None) -> dict:
    """The open gate, once it is not ``after``."""
    for _ in range(300):
        gate = (await h.state(run_id))["open_gate"]
        if gate and gate["gate_id"] != after:
            return gate
        await asyncio.sleep(0.01)
    raise AssertionError("no new gate")


async def finish(h, run_id: str) -> DatasetBrief:
    await h.wait_phase(run_id, "published")
    await h.wait_delivered(run_id)
    return DatasetBrief.model_validate_json(published(h, DATASET_BRIEF))


COMMENT = {
    "finding_id": "f1",
    "anchor": {"locator": "JobSat"},
    "severity": "major",
    "issue": "JobSat is a 1 to 10 rating",
    "author": "researcher",
}


async def test_run_publishes_a_valid_data_card_and_markdown(harness):
    content = await run_zip(harness)
    card = DataCard.model_validate_json(published(harness, "dataset.data_card/v1"))
    assert card.title == "SO survey" and card.n_rows == 200 and card.n_columns == 8
    assert (
        card.source.dataset_version_id == "dv-1" and card.source.codebook == "survey/codebook.csv"
    )
    assert card.source.sha256 == hashlib.sha256(content).hexdigest()
    assert card.split is not None and card.split.n_exploration + card.split.n_confirmation == 200
    assert card.unit_of_observation == "one survey respondent" and card.unit_source == "llm"
    assert card.variable("RemoteWork").description == "What RemoteWork holds"
    assert {a.actor for a in card.access} == {"code", "llm"}
    markdown = published(harness, "dataset.data_card_markdown/v1").decode()
    assert (
        "| # | Name | Label | Type | Measure | Role | Values | Missing | Valid | Flags |"
        in markdown
    )
    assert "How satisfied are you — with your job" in markdown


async def test_a_run_with_a_card_publishes_data_suggestions_for_a_new_direction(
    tmp_path, llm, monkeypatch
):
    asked = []

    def fake_search(ctx, problem, **kwargs):
        asked.append(kwargs["purpose"])
        found = [candidate(1, title="SO survey"), candidate(2)]
        return Candidates.model_validate(
            {"purpose": kwargs["purpose"], "brief": BRIEF, "candidates": found}
        )

    monkeypatch.setattr(suggest_step, "discover", fake_search)
    async with EngineHarness(
        build_spec(), tmp_path / "runs", client_factory=llm, settings={"explore": False}
    ) as h:
        await run_zip(h)
        document = DataSuggestions.model_validate_json(published(h, DATASET_DATA_SUGGESTIONS))
        markdown = published(h, "dataset.data_suggestions_markdown/v1").decode()
    assert asked == ["new_direction"]
    assert [c.candidate_id for c in document.suggestions[0].candidates] == ["C2"]  # not its own
    assert "## C2. Survey 2" in markdown and "SO survey" not in markdown


async def test_only_declared_files_are_published(harness):
    await run_zip(harness)
    names = sorted(m.filename for m, _ in harness.platform.artifacts.values())
    assert names == ["brief.json", "brief.md", "data_card.json", "data_card.md", "explore.md"]
    json.loads(published(harness, "dataset.data_card/v1"))  # strict JSON: no NaN literal
    json.loads(published(harness, DATASET_BRIEF))


async def test_auto_has_no_gate_and_the_brief_chooses_q1(harness):
    await run_zip(harness)
    assert "run.gate_opened" not in harness.platform.types()
    brief = DatasetBrief.model_validate_json(published(harness, DATASET_BRIEF))
    assert brief.chosen.question_id == "Q1" and brief.chosen.source == "proposed"
    assert brief.chosen.text == brief.question.text
    assert len(brief.questions) == 3 and brief.domains == []


async def test_the_proposed_questions_are_counted_and_ordered_by_code(harness):
    await run_zip(harness)
    brief = DatasetBrief.model_validate_json(published(harness, DATASET_BRIEF))
    got = [(q.id, q.variables[1], q.n_complete, q.model_extra["concerns"]) for q in brief.questions]
    # no objective: fewer concerns first, then more complete rows; Q3 holds a free-text predictor
    assert got[:2] == [("Q1", "YearsCode", 190, []), ("Q2", "RemoteWork", 184, [])]
    assert got[2][:3] == ("Q3", "Comment", 190) and "free text" in got[2][3][0]


async def test_a_researcher_objective_orders_matching_questions_first(harness):
    objective = "Does salary change how satisfied developers are?"
    await run_zip(harness, **case_params(objective, domains=("software engineering",)))
    brief = DatasetBrief.model_validate_json(published(harness, DATASET_BRIEF))
    assert brief.chosen.question_id == "Q1" and brief.question.variables == ["JobSat", "YearsCode"]
    assert brief.chosen.source == "proposed" and brief.domains == ["software engineering"]


async def test_light_run_stops_at_both_gates_and_the_brief_names_the_published_card(harness):
    run_id, _ = await start(harness, "light")
    card_gate = await next_gate(harness, run_id)
    assert card_gate["kind"] == "artifact_review"
    assert (await harness.answer(run_id, card_gate["gate_id"])).status_code == 200
    question_gate = await next_gate(harness, run_id, card_gate["gate_id"])
    assert question_gate["kind"] == "question"
    ids = [o["option_id"] for o in question_gate["options"]]
    assert ids == ["Q1", "Q2", "Q3", "rewrite"] and question_gate["default_option_id"] == "Q1"
    sent = await harness.answer(run_id, question_gate["gate_id"], action="answer", option_id="Q2")
    assert sent.status_code == 200, sent.text
    brief = await finish(harness, run_id)
    assert brief.chosen.question_id == "Q2"
    card_bytes = published(harness, "dataset.data_card/v1")
    assert brief.data_card_sha256 == hashlib.sha256(card_bytes).hexdigest()


async def test_text_typed_at_the_question_gate_is_the_researcher_refined_question(harness):
    run_id, _ = await start(harness, "light", **case_params("Does salary change satisfaction?"))
    gate = await next_gate(harness, run_id)
    await harness.answer(run_id, gate["gate_id"])
    gate = await next_gate(harness, run_id, gate["gate_id"])
    typed = "Is satisfaction tied to how long people have coded?"
    await harness.answer(run_id, gate["gate_id"], action="answer", option_id="Q1", text=typed)
    brief = await finish(harness, run_id)
    assert (brief.chosen.text, brief.chosen.source) == (typed, "researcher_refined")


async def test_card_send_back_reruns_describe_once_with_the_edits(harness, llm):
    run_id, _ = await start(harness, "light")
    first = await next_gate(harness, run_id)
    edits = [{"name": "JobSat", "field": "label", "value": "Job satisfaction"}]
    sent = await harness.answer(run_id, first["gate_id"], action="approve", params={"edits": edits})
    assert sent.status_code == 200, sent.text
    second = await next_gate(harness, run_id, first["gate_id"])
    await harness.answer(run_id, second["gate_id"])
    third = await next_gate(harness, run_id, second["gate_id"])
    assert third["kind"] == "question"  # the loop ran once and the run went on
    await harness.answer(run_id, third["gate_id"], action="answer", option_id="Q1")
    await finish(harness, run_id)
    card = DataCard.model_validate_json(published(harness, "dataset.data_card/v1"))
    assert card.variable("JobSat").label == "Job satisfaction"
    assert card.variable("JobSat").label_source == "researcher"
    assert len(llm.of("describe")) == 1  # an edit alone needs no new model pass


async def test_card_comment_runs_a_new_describe_pass_over_the_named_variables(harness, llm):
    run_id, _ = await start(harness, "light")
    first = await next_gate(harness, run_id)
    await harness.answer(run_id, first["gate_id"], action="comment", findings=[COMMENT])
    second = await next_gate(harness, run_id, first["gate_id"])
    await harness.answer(run_id, second["gate_id"])
    calls = llm.of("describe")
    assert len(calls) == 2 and calls[1].names == ["JobSat"]
    assert "JobSat is a 1 to 10 rating" in calls[1].user


async def test_question_send_back_reruns_propose_once(harness, llm):
    run_id, _ = await start(harness, "light")
    gate = await next_gate(harness, run_id)
    await harness.answer(run_id, gate["gate_id"])
    first = await next_gate(harness, run_id, gate["gate_id"])
    await harness.answer(
        run_id, first["gate_id"], action="answer", option_id="rewrite", text="ask about languages"
    )
    second = await next_gate(harness, run_id, first["gate_id"])
    await harness.answer(run_id, second["gate_id"], action="answer", option_id="Q3")
    brief = await finish(harness, run_id)
    assert brief.chosen.question_id == "Q3"
    calls = llm.of("propose")
    assert len(calls) == 2 and "ask about languages" in calls[1].user


@pytest.mark.parametrize("kind", ["test", "compare", "explain"])
async def test_a_run_that_is_not_exploring_publishes_the_card_and_no_brief(harness, llm, kind):
    await run_zip(harness, **case_params("Does salary change satisfaction?", kind=kind))
    names = sorted(m.filename for m, _ in harness.platform.artifacts.values())
    assert names == ["data_card.json", "data_card.md", "explore.md"]
    assert llm.of("propose") == []
    assert [m.primary for m, _ in harness.platform.artifacts.values() if m.primary] == [True]
    DataCard.model_validate_json(published(harness, "dataset.data_card/v1"))


async def test_a_light_run_that_is_not_exploring_opens_no_question_gate(harness):
    run_id, _ = await start(harness, "light", **case_params("Does salary change?", kind="test"))
    card_gate = await next_gate(harness, run_id)
    assert card_gate["kind"] == "artifact_review"
    await harness.answer(run_id, card_gate["gate_id"])
    await harness.wait_phase(run_id, "published")
    await harness.wait_delivered(run_id)
    opened = [e for e in await harness.events(run_id) if e["type"] == "run.gate_opened"]
    assert [e["payload"].get("gate_id") for e in opened] == [card_gate["gate_id"]]


async def test_a_run_whose_questions_are_all_untraceable_fails_clearly(tmp_path):
    bad = ScriptedLLM(propose=lambda c: {"questions": [{"id": "Q1", "text": "x"}]})
    async with EngineHarness(
        build_spec(),
        tmp_path / "runs",
        client_factory=bad,
        settings={"explore": False, "suggest": False},
    ) as h:
        run_id, _ = await start(h)
        state = await h.wait_phase(run_id, "failed")
    assert state["failure"]["code"] == "VALIDATION_ERROR"
    assert "No research question could be written" in state["failure"]["message"]


async def test_run_without_the_dataset_fails_with_a_clear_message(harness):
    run_id = await harness.create("auto")
    state = await harness.wait_phase(run_id, "failed")
    assert state["failure"]["code"] == "VALIDATION_ERROR"
    assert ("This stage needs a dataset: start the run with a dataset version") in state["failure"][
        "message"
    ]


async def test_a_fake_explore_reaches_propose_the_card_access_and_the_published_report(
    tmp_path, llm, monkeypatch
):
    load, agent = fake_df(table_events([{"g": "a", "n": 9}]))
    monkeypatch.setattr(explore, "load_df", load)
    async with EngineHarness(
        build_spec(),
        tmp_path / "runs",
        client_factory=llm,
        settings={"explore": True, "suggest": False},
    ) as h:
        await run_zip(h)
        report = published(h, "dataset.explore_report/v1").decode()
        card = DataCard.model_validate_json(published(h, "dataset.data_card/v1"))
        brief_md = published(h, "dataset.brief_markdown/v1").decode()
    assert len(agent.runs) == 3
    assert (
        "Analyst notes (model text)" in report
        and "Table: Group sizes (1 rows x 2 columns)" in report
    )
    assert "| a | 9 |" not in report and "print(1)" in report
    assert [a.actor for a in card.access if a.rows == "exploration"] == ["data_formulator"]
    assert "data_formulator saw exploration rows" in brief_md
    prompt = llm.of("propose")[0].user
    assert "Exploration (exploratory, on the exploration rows only; not evidence)" in prompt
    assert "Groups differ." in prompt and "Variables:\n" in prompt


async def test_a_run_without_data_formulator_records_the_gap_and_goes_on(
    tmp_path, llm, monkeypatch
):
    def missing():
        raise ImportError("no data_formulator")

    monkeypatch.setattr(explore, "load_df", missing)
    async with EngineHarness(
        build_spec(),
        tmp_path / "runs",
        client_factory=llm,
        settings={"explore": True, "suggest": False},
    ) as h:
        await run_zip(h)
        card = DataCard.model_validate_json(published(h, "dataset.data_card/v1"))
        brief = DatasetBrief.model_validate_json(published(h, DATASET_BRIEF))
    assert any(g.startswith("explore: skipped") for g in card.gaps)
    assert {a.actor for a in card.access} == {"code", "llm"} and brief.question is not None
    assert "Exploration (exploratory" in llm.of("propose")[0].user


async def test_rewrite_is_offered_only_while_a_pass_is_left(harness, llm):
    """A third "None of these" once went forward with the default and dropped the note."""
    run_id, _ = await start(harness, "light")
    gate = await next_gate(harness, run_id)
    await harness.answer(run_id, gate["gate_id"])
    offered = []
    for n in range(3):
        gate = await next_gate(harness, run_id, gate["gate_id"])
        ids = [o["option_id"] for o in gate["options"]]
        offered.append("rewrite" in ids)
        choice = "rewrite" if "rewrite" in ids else "Q1"
        await harness.answer(
            run_id, gate["gate_id"], action="answer", option_id=choice, text=f"note {n}"
        )
    assert offered == [True, True, False]
    brief = await finish(harness, run_id)
    assert brief.chosen.question_id == "Q1" and len(llm.of("propose")) == 3
    assert brief.chosen.source == "proposed"  # the last note is recorded, not the question text


def asking(call):
    """The default reply plus one open question about RemoteWork."""
    reply = default_describe(call)
    reply["open_questions"] = [
        {
            "variables": ["RemoteWork"],
            "question": "Is Hybrid a real answer?",
            "options": [
                {"id": "m", "label": "Treat Hybrid as missing", "effect": "missing"},
                {"id": "k", "label": "Keep Hybrid", "effect": "keep"},
            ],
            "recommended": "k",
            "why": "Hybrid might be a placeholder",
        }
    ]
    return reply


async def test_a_describe_rerun_does_not_ask_settled_questions(tmp_path):
    llm = ScriptedLLM(describe=asking)
    async with EngineHarness(
        build_spec(),
        tmp_path / "runs",
        client_factory=llm,
        settings={"explore": False, "suggest": False},
    ) as h:
        run_id, _ = await start(h, "light")
        ask = await next_gate(h, run_id)
        assert ask["kind"] == "question" and ask["gate_id"] == "ask_user-1"
        await h.answer(run_id, ask["gate_id"], action="answer", option_id="m")
        first = await next_gate(h, run_id, ask["gate_id"])
        assert first["kind"] == "artifact_review"
        await h.answer(run_id, first["gate_id"], action="comment", findings=[COMMENT])
        second = await next_gate(h, run_id, first["gate_id"])
        assert second["kind"] == "artifact_review"  # no second question gate in between
        assert len(llm.of("describe")) == 2
        assert "Is Hybrid a real answer? -> Treat Hybrid as missing" in llm.of("describe")[1].user
        await h.answer(run_id, second["gate_id"])
        third = await next_gate(h, run_id, second["gate_id"])
        await h.answer(run_id, third["gate_id"], action="answer", option_id="Q1")
        await finish(h, run_id)
        assert len(h.platform.of_type("dataset.ask_user")) == 1
        card = DataCard.model_validate_json(published(h, "dataset.data_card/v1"))
    assert [(d.by, d.option) for d in card.decisions] == [("researcher", "m")]
    assert "Hybrid" in card.variable("RemoteWork").missing_values


async def test_auto_run_records_agent_decisions(tmp_path):
    llm = ScriptedLLM(describe=asking)
    async with EngineHarness(
        build_spec(),
        tmp_path / "runs",
        client_factory=llm,
        settings={"explore": False, "suggest": False},
    ) as h:
        await run_zip(h)
        assert "run.gate_opened" not in h.platform.types()
        assert len(h.platform.of_type("dataset.ask_user_answered")) == 1
        card = DataCard.model_validate_json(published(h, "dataset.data_card/v1"))
    assert [(d.by, d.option) for d in card.decisions] == [("agent", "k")]
    assert card.variable("RemoteWork").missing_values == ["NA"]


async def test_a_pause_while_describe_asks_resumes_without_calling_the_model(tmp_path):
    llm = ScriptedLLM(describe=asking)
    async with EngineHarness(
        build_spec(),
        tmp_path / "runs",
        client_factory=llm,
        settings={"explore": False, "suggest": False},
    ) as h:
        run_id, _ = await start(h, "light")
        ask = await next_gate(h, run_id)
        calls = len(llm.calls)
        await h.pause(run_id)
        await h.wait_phase(run_id, "paused")
        await h.resume(run_id)
        again = await next_gate(h, run_id)
        assert again["gate_id"] == ask["gate_id"] and len(llm.calls) == calls
        await h.answer(run_id, ask["gate_id"], action="answer", option_id="m")
        card_gate = await next_gate(h, run_id, ask["gate_id"])
        assert card_gate["kind"] == "artifact_review" and len(llm.calls) == calls


async def test_a_rerun_with_the_same_inputs_resumes_from_the_copied_steps(harness, llm):
    content = make.so_zip_bytes()
    ref = harness.platform.add_input(PLATFORM_DATASET, content)
    inputs = {"artifacts": [ref], "params": dataset_params(content)}
    first = await harness.create("auto", inputs=inputs)
    await harness.wait_phase(first, "published")
    calls = len(llm.calls)
    again = {**inputs, "prior_engine_run_id": first}
    second = await harness.create("auto", stage_run_id="sr-2", inputs=again)
    await harness.wait_phase(second, "published")
    reused = [e for e in await harness.events(second) if e["type"] == "dataset.run_reused"]
    steps = [s.key for s in build_spec().steps]
    assert [e["payload"]["steps"] for e in reused] == [steps]
    assert len(llm.calls) == calls


async def test_the_send_back_note_and_findings_reach_describe_and_propose(harness, llm):
    content = make.so_zip_bytes()
    ref = harness.platform.add_input(PLATFORM_DATASET, content)
    feedback = {
        "source_stage_key": "experiment_design",
        "note": "Treat blank WorkExp as zero experience.",
        "findings": [
            {
                "finding_id": "R1",
                "anchor": {"locator": "variable:WorkExp"},
                "severity": "major",
                "issue": "Blank answers are read as missing.",
                "suggestion": "Ask whether a blank means 0.",
                "author": "researcher",
            }
        ],
    }
    inputs = {"artifacts": [ref], "params": dataset_params(content), "feedback": [feedback]}
    run_id = await harness.create("auto", inputs=inputs)
    await harness.wait_phase(run_id, "published")
    for step in ("describe", "propose"):
        prompt = llm.of(step)[0].user
        assert "Feedback from the research lead:" in prompt
        assert "Treat blank WorkExp as zero experience." in prompt
        assert "R1 variable:WorkExp: Blank answers are read as missing." in prompt
        assert "(suggestion: Ask whether a blank means 0.)" in prompt


# -- a run without a dataset finds a public one -------------------------------------------------


def _found(*candidates) -> Candidates:
    return Candidates.model_validate({"brief": BRIEF, "candidates": list(candidates)})


@pytest.fixture
def public(monkeypatch):
    """The search returns two candidates; the Platform import returns a ref that serves a csv."""
    calls = SimpleNamespace(searches=[], imports=[])

    def search(ctx, problem, **kwargs):
        calls.searches.append((problem, kwargs))
        return _found(candidate(1), manual(2))

    monkeypatch.setattr(discover_step, "discover", search)
    monkeypatch.setattr(
        RunContext,
        "import_dataset_blocking",
        lambda self, body: calls.imports.append(body) or SimpleNamespace(artifact_id="dv-9"),
    )
    monkeypatch.setattr(RunContext, "download_blocking", lambda self, ref: make.so_csv_bytes(60))
    return calls


async def start_without_dataset(h, mode: str) -> str:
    return await h.create(
        mode,
        inputs={
            "artifacts": [],
            "params": case_params("Does salary change satisfaction?", kind="test"),
        },
    )


async def test_a_light_run_without_a_dataset_imports_the_chosen_one_and_publishes_the_card(
    harness, public
):
    run_id = await start_without_dataset(harness, "light")
    gate = await next_gate(harness, run_id)
    assert gate["kind"] == "question"
    assert [o["option_id"] for o in gate["options"]] == ["C1", "search_again", "none"]
    assert "needs access: Sign a data use agreement" in gate["prompt"]
    sent = await harness.answer(run_id, gate["gate_id"], action="answer", option_id="C1")
    assert sent.status_code == 200, sent.text
    card_gate = await next_gate(harness, run_id, gate["gate_id"])
    assert card_gate["kind"] == "artifact_review"
    await harness.answer(run_id, card_gate["gate_id"])
    await harness.wait_phase(run_id, "published")
    await harness.wait_delivered(run_id)
    card = DataCard.model_validate_json(published(harness, "dataset.data_card/v1"))
    assert card.n_rows == 60 and card.source.dataset_version_id == "dv-9"
    assert card.source.license == "CC0 1.0" and card.source.citation.startswith("Survey 1.")
    assert describe.PUBLIC_CAVEAT in card.caveats
    assert public.imports[0].file_url == "https://example.org/1.csv"
    assert public.searches[0][1]["max_shown"] == 8
    names = sorted(m.filename for m, _ in harness.platform.artifacts.values())
    assert "candidates.json" in names and "candidates.md" in names


async def test_an_auto_run_without_a_dataset_takes_the_first_open_candidate(harness, public):
    run_id = await start_without_dataset(harness, "auto")
    await harness.wait_phase(run_id, "published")
    assert "run.gate_opened" not in harness.platform.types()
    assert public.imports[0].record_id == "rec-1"
    card = DataCard.model_validate_json(published(harness, "dataset.data_card/v1"))
    assert describe.PUBLIC_CAVEAT in card.caveats


async def test_none_at_the_dataset_gate_ends_the_run_with_the_error(harness, public):
    run_id = await start_without_dataset(harness, "light")
    gate = await next_gate(harness, run_id)
    await harness.answer(run_id, gate["gate_id"], action="answer", option_id="none")
    state = await harness.wait_phase(run_id, "failed")
    assert state["failure"]["code"] == "NO_DATASET_CHOSEN"
    assert public.imports == []


async def test_a_run_with_a_dataset_never_searches(harness, public):
    await run_zip(harness)
    assert public.searches == [] and public.imports == []
    card = DataCard.model_validate_json(published(harness, "dataset.data_card/v1"))
    assert describe.PUBLIC_CAVEAT not in card.caveats and card.source.license is None
