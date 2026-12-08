from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest
from logos_contract import (
    Charter,
    Clarification,
    Inputs,
    Intent,
    IntentKind,
    Problem,
    Reference,
    ResearchCase,
    ResearchQuestion,
    Seal,
)

from management.core.errors import APIError
from management.research import case

pytestmark = pytest.mark.unit


def _run(*, kind=IntentKind.test, problem="Does sleep predict exam scores?", **updates):
    value = ResearchCase(
        intent=Intent(kind=kind, text="Choose a useful research question"),
        problem=Problem(text=problem) if problem is not None else None,
        domains=["Education"],
        dataset_version_id="dataset-version" if kind == IntentKind.explore_dataset else None,
        **updates,
    )
    return SimpleNamespace(research_case=value.model_dump(mode="json"))


def _charter(**updates):
    return Charter(
        objectives=["Answer the research question"],
        success_criteria=["A result can be interpreted"],
        **updates,
    )


def test_new_case_requires_a_dataset_for_dataset_exploration():
    with pytest.raises(APIError) as error:
        case.new_case(
            intent=Intent(kind=IntentKind.explore_dataset, text="Find a question in the data"),
            problem=None,
            context="",
            constraints=[],
            references=[],
            domains=[],
            dataset_version_id=None,
        )

    assert (error.value.status_code, error.value.code) == (422, "CASE_DATASET_REQUIRED")


def test_new_case_requires_a_problem_for_non_exploratory_intents():
    with pytest.raises(APIError) as error:
        case.new_case(
            intent=Intent(kind=IntentKind.test, text="Test a research question"),
            problem=None,
            context="",
            constraints=[],
            references=[],
            domains=[],
            dataset_version_id=None,
        )

    assert (error.value.status_code, error.value.code) == (422, "CASE_PROBLEM_REQUIRED")


def test_new_case_builds_a_researcher_problem_and_reports_validation_location():
    built = case.new_case(
        intent=Intent(kind=IntentKind.test, text="Test a research question"),
        problem="Does sleep predict exam scores?",
        context="A school cohort",
        constraints=["No causal claim"],
        references=[Reference(citation="doi:10.1234/example")],
        domains=["Education"],
        dataset_version_id=None,
    )
    assert built.problem.source == "researcher"
    assert built.problem.text == "Does sleep predict exam scores?"

    with pytest.raises(APIError) as error:
        case.new_case(
            intent=Intent(kind=IntentKind.test, text="Test a research question"),
            problem="Does sleep predict exam scores?",
            context="",
            constraints=["x" * 501],
            references=[],
            domains=[],
            dataset_version_id=None,
        )
    assert error.value.code == "VALIDATION_ERROR"
    assert "constraint" in error.value.message


def test_draft_case_accepts_clarifications_and_charter_domain_comes_from_the_case():
    run = _run()
    clarification = Clarification(question="Which outcome matters?", answer="The final score")
    case.add_clarifications(run, [clarification])
    assert case.load(run).clarifications == [clarification]
    assert case.load(run).version == 2

    charter = case.write_charter(run, _charter())
    stored = case.load(run)
    assert charter is None
    assert stored.charter.profile.domain == "education"
    assert stored.version == 3

    case.settle(run)
    assert case.load(run).status == "settled"
    with pytest.raises(APIError) as error:
        case.add_clarifications(run, [clarification])
    assert error.value.code == "CASE_SETTLED"


def test_provenance_and_data_reference_keep_only_safe_public_fields():
    connection = case.connection_provenance(
        "connection",
        {
            "connection_kind": "postgres",
            "fetched_at": "2026-12-04T10:00:00Z",
            "source": {"type": "query", "text": "private SQL"},
            "name": "secret connection name",
        },
    )
    assert connection == {
        "connection_kind": "postgres",
        "fetched_at": "2026-12-04T10:00:00Z",
        "selection": "query",
    }
    assert case.connection_provenance("public", {}) == {}
    assert case.public_provenance(
        "public",
        {
            "license": " CC-BY ",
            "citation": "A dataset",
            "doi": "10.1234/data",
            "source_url": "https://example.test/data",
            "private": object(),
        },
    ) == {
        "license": " CC-BY ",
        "citation": "A dataset",
        "doi": "10.1234/data",
        "source_url": "https://example.test/data",
    }

    run = _run()
    assert (
        case.add_snapshot_reference(run, {"by": "agent", "states": {}, "citation": "No DOI"})
        == "no_doi"
    )
    assert (
        case.add_snapshot_reference(
            run,
            {
                "by": "researcher",
                "states": {"doi": "confirmed", "citation": "confirmed"},
                "doi": "10.1234/data",
                "citation": "Smith, 2022. A dataset",
            },
        )
        is None
    )
    stored = case.load(run)
    assert stored.references[0].doi == "10.1234/data"
    assert stored.references[0].role == "data"
    assert (
        case.add_snapshot_reference(
            run,
            {
                "states": {"doi": "proposed"},
                "doi": "10.1234/other",
                "citation": "Smith, 2022. Other dataset",
            },
        )
        == "doi_unconfirmed"
    )


def test_snapshot_reference_requires_a_confirmed_doi_and_can_complete_a_structured_citation():
    reference = case.snapshot_reference(
        {
            "states": {"doi": "confirmed", "citation": "confirmed"},
            "doi": "10.1234/ABC",
            "citation": "A study of scores",
            "creators": ["Smith", "Jones"],
            "year": 2022,
        }
    )
    assert reference is not None
    assert reference.citation.startswith("Smith et al., 2022.")
    assert reference.doi == "10.1234/abc"

    proposed = case.snapshot_reference(
        {
            "by": "agent",
            "states": {"citation": "proposed"},
            "citation": "Smith et al. (2022)",
        }
    )
    assert proposed is not None and proposed.doi is None
    assert case.snapshot_reference({"states": {"doi": "confirmed"}, "doi": "10.1234/x"}) is None
    assert case._gap_of({"states": {"doi": "none_by_nature"}}) is None
    assert (
        case._gap_of({"doi": "10.1234/x", "states": {"doi": "confirmed"}, "datacite": "failed"})
        == "lookup_failed"
    )


def test_problem_pin_and_case_amendment_disclose_the_change():
    run = _run(kind=IntentKind.explore_dataset, problem=None)
    question = ResearchQuestion(
        text="Which study habit predicts the final exam score?",
        proposed_by="agent",
        refs=["card:q1"],
    )
    amendment = case.pin_problem(run, question)
    assert amendment is not None
    assert case.load(run).problem.source == "hypothesis_proposed"
    assert case.load(run).amendments[0].reason == case.PINNED_REASON

    case.settle(run, charter=_charter())
    amendment = case.amend(
        run,
        {"problem": "Which study habit predicts the final exam score?"},
        "The original question needs a clearer outcome.",
    )
    assert amendment.fields == ["problem"]
    assert case.load(run).version == 4
    assert case.load(run).problem.source == "researcher"

    with pytest.raises(APIError) as error:
        case.amend(run, {"status": "draft"}, "This reason is long enough")
    assert error.value.code == "CASE_AMENDMENT_INVALID"


def test_case_views_filter_replaced_inputs_and_normalize_posture_and_title():
    run = _run()
    inputs = Inputs(params={"topic": "old", "objective": "old", "keep": "yes", "seal": "old"})
    carried = case.with_case(inputs, run)
    assert carried.params == {"keep": "yes", "seal": "old", "case": run.research_case}

    seal = Seal(
        seal_id="seal",
        research_run_id="run",
        plan_sha256="p",
        spec_sha256="s",
        case_version=1,
        dataset_version_id="dataset",
        snapshot_sha256="snapshot",
        card_sha256="card",
        split_mask_sha256=None,
        confirmatory=False,
        created_at=datetime.now(UTC),
    )
    assert case.with_seal(inputs, seal).params["seal"]["seal_id"] == "seal"
    assert "seal" not in case.with_seal(inputs, None).params
    assert case.title(case.load(run), None) == "Does sleep predict exam scores?"
    assert (
        case.title(case.load(_run(kind=IntentKind.explore_dataset, problem=None)), None)
        == "Explore dataset"
    )
    assert case.profile_domain(case.load(run)) == "education"
    assert case.run_posture(run) == "confirmatory"
    assert case.posture_error(
        Intent(kind="explain", text="Explain a research question"),
        _charter(risk_posture="confirmatory"),
    )


class _FileStore:
    def __init__(self, body):
        self.body = body

    async def open(self, _key):
        yield self.body


class _ScalarQueue:
    def __init__(self, *values):
        self.values = list(values)

    async def scalar(self, _query):
        return self.values.pop(0)


@pytest.mark.asyncio
async def test_problem_and_pinned_question_are_read_from_the_latest_artifact():
    brief = {
        "data_card_sha256": "a" * 64,
        "questions": [{"id": "q1", "text": "A valid question in the data", "variables": ["score"]}],
        "chosen": {
            "question_id": "q1",
            "text": "Does study time predict exam scores?",
            "source": "proposed",
        },
    }
    artifact = SimpleNamespace(storage_key="brief.json")
    app_state = SimpleNamespace(file_store=_FileStore(__import__("json").dumps(brief).encode()))
    found = await case.problem_from_brief(
        _ScalarQueue(artifact), app_state, SimpleNamespace(id=uuid4())
    )
    assert found == Problem(text="Does study time predict exam scores?", source="dataset_proposed")

    question = {
        "question": {
            "text": "  Which study habit predicts the final exam score?  ",
            "proposed_by": "agent",
            "refs": ["card:q1"],
        }
    }
    app_state.file_store = _FileStore(__import__("json").dumps(question).encode())
    pinned, reason = await case.pinned_question(
        _ScalarQueue(SimpleNamespace(storage_key="hypotheses.json")),
        app_state,
        SimpleNamespace(id=uuid4()),
    )
    assert pinned.text == "Which study habit predicts the final exam score?"
    assert reason is None


@pytest.mark.asyncio
async def test_missing_or_unreadable_case_artifacts_return_open_state_or_actionable_errors():
    app_state = SimpleNamespace(file_store=_FileStore(b"not json"))
    no_artifact = await case.problem_from_brief(
        _ScalarQueue(None, SimpleNamespace(id="card")), app_state, SimpleNamespace(id=uuid4())
    )
    assert no_artifact is None

    with pytest.raises(APIError) as error:
        await case.problem_from_brief(
            _ScalarQueue(None, None), app_state, SimpleNamespace(id=uuid4())
        )
    assert error.value.code == "CASE_PROBLEM_MISSING"

    with pytest.raises(APIError) as error:
        await case.problem_from_brief(
            _ScalarQueue(SimpleNamespace(storage_key="broken")),
            app_state,
            SimpleNamespace(id=uuid4()),
        )
    assert error.value.code == "CASE_PROBLEM_MISSING"

    long_question = {
        "question": {
            "text": "x" * 2001,
            "proposed_by": "agent",
        }
    }
    app_state.file_store = _FileStore(__import__("json").dumps(long_question).encode())
    found, reason = await case.pinned_question(
        _ScalarQueue(SimpleNamespace(storage_key="long")), app_state, SimpleNamespace(id=uuid4())
    )
    assert found is None
    assert "characters" in reason
