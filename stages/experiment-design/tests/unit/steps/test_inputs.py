import json
from types import SimpleNamespace

import pytest
from logos_contract import (
    EXPERIMENT_DESIGN_EXP_PLAN,
    HYPOTHESIS_HYPOTHESES,
    REVIEW_FINDINGS,
    SELECTION_HYPOTHESIS_IDS,
    ArtifactRef,
    Decisions,
    PipelineFeedback,
)
from logos_contract.artifacts import HYPOTHESIS_EVIDENCE
from logos_engine import InputFile, StepError

from logos_experiment_design.inputs import quantity_values, selected_hypotheses, write_hypotheses
from logos_experiment_design.persistence.store import RunStore
from logos_experiment_design.workflow.plan_rules import unmatched_numbers
from tests.support.case import CASE, PARAMS


def _ref(schema, artifact_id="a1"):
    return ArtifactRef.model_validate(
        {
            "artifact_id": artifact_id,
            "schema": schema,
            "version": 1,
            "sha256": "0" * 64,
            "download_url": "http://x/" + artifact_id,
        }
    )


def _ctx(tmp_path, documents, *, params=None, decisions=None, feedback=(), history=()):
    inputs = []
    for n, (schema, body) in enumerate(documents):
        path = tmp_path / f"in{n}.json"
        path.write_text(body if isinstance(body, str) else json.dumps(body), encoding="utf-8")
        inputs.append(InputFile(_ref(schema, f"a{n}"), path))
    old = []
    for n, (schema, body) in enumerate(history):
        path = tmp_path / f"old{n}.md"
        path.write_text(body, encoding="utf-8")
        old.append(InputFile(_ref(schema, f"h{n}"), path))
    request = SimpleNamespace(inputs=SimpleNamespace(decisions=decisions, feedback=list(feedback)))
    return SimpleNamespace(
        inputs=inputs, history=old, params=PARAMS if params is None else params, request=request
    )


TYPED = {"prediction": "> 0", "falsify": {"text": "No gain", "zone": [None, 0], "unit": "points"}}
HYPOTHESES = {
    "hypotheses": [
        {
            "id": "H1",
            "statement": "First",
            "evidence_refs": ["c1"],
            "predictions": ["p1", "p2"],
            **TYPED,
        },
        {"id": "H2", "statement": "Second", **TYPED},
    ]
}
EVIDENCE = {
    "cards": [
        {"card_id": "c1", "title": "A paper", "year": 2024, "data": "ImageNet", "findings": "up"}
    ]
}


def test_renders_hypotheses_with_their_cited_evidence(tmp_path):
    ctx = _ctx(tmp_path, [(HYPOTHESIS_HYPOTHESES, HYPOTHESES), (HYPOTHESIS_EVIDENCE, EVIDENCE)])
    text = write_hypotheses(ctx, tmp_path / "out").read_text(encoding="utf-8")
    assert text.startswith("# Hypotheses\n\n## H1: First")
    assert "- **predictions:** \n  - p1\n  - p2" in text
    assert "### Evidence\n\n- A paper (2024)\n  - Data: ImageNet" in text
    assert "## H2: Second" in text


def test_selection_keeps_only_the_chosen_hypotheses(tmp_path):
    decisions = Decisions(actor="user", selection={SELECTION_HYPOTHESIS_IDS: ["H2"]})
    ctx = _ctx(tmp_path, [(HYPOTHESIS_HYPOTHESES, HYPOTHESES)], decisions=decisions)
    text = write_hypotheses(ctx, tmp_path / "out").read_text(encoding="utf-8")
    assert "## H2: Second" in text and "H1" not in text


def test_unknown_selection_and_malformed_document_are_validation_errors(tmp_path):
    decisions = Decisions(actor="user", selection={SELECTION_HYPOTHESIS_IDS: ["H9"]})
    ctx = _ctx(tmp_path, [(HYPOTHESIS_HYPOTHESES, HYPOTHESES)], decisions=decisions)
    with pytest.raises(StepError) as unknown:
        write_hypotheses(ctx, tmp_path / "out")
    assert unknown.value.code == "VALIDATION_ERROR"
    for body in ({"hypotheses": []}, {"hypotheses": [{"id": "H1"}]}, "not json"):
        ctx = _ctx(tmp_path, [(HYPOTHESIS_HYPOTHESES, body)])
        with pytest.raises(StepError) as bad:
            write_hypotheses(ctx, tmp_path / "out")
        assert bad.value.code == "VALIDATION_ERROR"
    with pytest.raises(StepError):
        write_hypotheses(_ctx(tmp_path, []), tmp_path / "out")


def test_an_invalid_evidence_document_is_skipped_not_fatal(tmp_path):
    ctx = _ctx(
        tmp_path,
        [(HYPOTHESIS_HYPOTHESES, HYPOTHESES), (HYPOTHESIS_EVIDENCE, {"cards": [{"x": 1}]})],
    )
    text = write_hypotheses(ctx, tmp_path / "out").read_text(encoding="utf-8")
    assert "## H1: First" in text and "### Evidence" not in text


def test_guidance_and_known_issues_are_appended(tmp_path):
    report = {
        "round": 1,
        "reviewed_artifact_id": "a0",
        "reviewer_model": "m",
        "passed": False,
        "findings": [
            {
                "finding_id": "F1",
                "author": "reviewer",
                "anchor": {"locator": "item:H1"},
                "severity": "blocking",
                "category": "other",
                "kind": "fix",
                "issue": "Not falsifiable",
            },
            {
                "finding_id": "F2",
                "author": "reviewer",
                "anchor": {"locator": "item:H2"},
                "severity": "minor",
                "category": "other",
                "kind": "fix",
                "issue": "Wording",
            },
        ],
    }
    ctx = _ctx(
        tmp_path,
        [(HYPOTHESIS_HYPOTHESES, HYPOTHESES), (REVIEW_FINDINGS, report)],
        params={**PARAMS, "guidance": ["Use two seeds"]},
    )
    text = write_hypotheses(ctx, tmp_path / "out").read_text(encoding="utf-8")
    assert "## Known issues from hypothesis review" in text
    assert "[F1] (blocking) item:H1: Not falsifiable" in text and "F2" not in text
    assert text.endswith("## Research lead brief\n\n- Use two seeds\n")
    bad = _ctx(tmp_path, [(HYPOTHESIS_HYPOTHESES, HYPOTHESES)], params={**PARAMS, "guidance": "no"})
    with pytest.raises(StepError):
        write_hypotheses(bad, tmp_path / "out2")


def _case(**changes):
    return {**CASE, **changes}


def _section(tmp_path, case):
    ctx = _ctx(tmp_path, [(HYPOTHESIS_HYPOTHESES, HYPOTHESES)], params={"case": case})
    text = write_hypotheses(ctx, tmp_path / "out").read_text(encoding="utf-8")
    return text.split("\n## Research case\n\n", 1)[1]


def test_the_case_section_carries_problem_intent_context_constraints_and_the_charter(tmp_path):
    charter = {
        "objectives": ["Settle the claim"],
        "success_criteria": ["Lower bound above zero"],
        "scope_out": ["Training a new model"],
        "kill_criteria": ["Baseline unavailable"],
        "assumptions": ["Seeds are independent"],
    }
    text = _section(tmp_path, _case(charter=charter))
    assert text == (
        "- **Problem:** Does the new method beat the baseline on the held-out data?\n"
        "- **Intent (test):** Decide whether to adopt the new method in production\n"
        "- **Context:**\n  A small team with one GPU and a fixed benchmark.\n"
        "- **Constraints:**\n  - Use at most 2 GPU hours per experiment\n"
        "- **Design posture (PI charter):** exploratory\n"
        "- **Objectives (PI charter):**\n  - Settle the claim\n"
        "- **Success criteria (PI charter):**\n  - Lower bound above zero\n"
        "- **Kill criteria (PI charter):**\n  - Baseline unavailable\n"
        "- **Out of scope (PI charter):**\n  - Training a new model\n"
        "- **Assumptions (PI charter):**\n  - Seeds are independent\n"
    )


def test_the_case_section_lists_the_references_the_researcher_named(tmp_path):
    refs = [
        {"citation": "doi:10.18653/v1/2020.emnlp-main.550", "note": "baseline retriever"},
        {"citation": "Smith 2020,\nSleep and exams"},
    ]
    text = _section(tmp_path, _case(references=refs, charter=None))
    assert (
        "- **References the researcher named:**\n"
        "  - doi:10.18653/v1/2020.emnlp-main.550 (baseline retriever)\n"
        "  - Smith 2020, Sleep and exams\n"
    ) in text
    assert text.index("Constraints") < text.index("References the researcher named")
    assert "References" not in _section(tmp_path, _case(references=[], charter=None))


def test_empty_parts_of_the_case_are_left_out(tmp_path):
    text = _section(tmp_path, _case(context="", constraints=[], charter=None))
    assert text.count("- **") == 3 and "Context" not in text and "Constraints" not in text
    assert "Clarifications" not in text and "Amendments" not in text
    thin = {"objectives": ["Settle the claim"], "success_criteria": ["Lower bound above zero"]}
    text = _section(tmp_path, _case(constraints=[], charter=thin))
    assert "Success criteria" in text and "Out of scope" not in text and "Assumptions" not in text


@pytest.mark.parametrize(
    "kind, posture",
    [("test", "confirmatory"), ("compare", "confirmatory"), ("explain", "exploratory")],
)
def test_the_design_posture_follows_the_intent_without_a_charter(tmp_path, kind, posture):
    case = _case(charter=None, intent={"kind": kind, "text": "Decide what to do next"})
    assert f"- **Design posture (intent):** {posture}\n" in _section(tmp_path, case)


def test_the_design_posture_follows_the_dataset_intent_without_a_charter(tmp_path):
    case = _case(
        charter=None,
        intent={"kind": "explore_dataset", "text": "Find what the data can answer"},
        dataset_version_id="dv-1",
    )
    assert "- **Design posture (intent):** exploratory\n" in _section(tmp_path, case)


def test_the_charter_posture_wins_over_the_intent(tmp_path):
    base = {"objectives": ["Settle it"], "success_criteria": ["A clear result"]}
    for posture in ("confirmatory", "exploratory"):
        other = "explain" if posture == "confirmatory" else "test"
        case = _case(
            intent={"kind": other, "text": "Decide what to do next"},
            charter={**base, "risk_posture": posture},
        )
        assert f"- **Design posture (PI charter):** {posture}\n" in _section(tmp_path, case)


def test_clarifications_and_amendments_are_in_the_case_section(tmp_path):
    case = _case(
        clarifications=[{"question": "Which benchmark?", "answer": "The held-out split"}],
        amendments=[
            {
                "version": 2,
                "fields": ["constraints", "context"],
                "reason": "The GPU budget was cut",
                "at": "2026-10-22T10:00:00Z",
            }
        ],
    )
    text = _section(tmp_path, case)
    assert "- **Clarifications (researcher's answers):**\n  - Q: Which benchmark?" in text
    assert "A: The held-out split" in text
    assert "- **Amendments (changes after the case settled):**\n" in text
    assert "  - v2, constraints, context: The GPU budget was cut\n" in text


def test_free_text_in_the_case_cannot_add_a_heading(tmp_path):
    case = _case(
        problem={"text": "Does it work?\n## H9 injected heading"},
        context="Background\n## H8: another heading\n\nMore background",
        constraints=["Keep it\n# small"],
    )
    text = _section(tmp_path, case)
    assert not [line for line in text.splitlines() if line.startswith("#")]
    assert "#### H8: another heading" in text and "Does it work? ## H9 injected heading" in text
    assert "  More background" in text and "  \n" not in text


@pytest.mark.parametrize(
    "params, message",
    [
        ({}, "missing"),
        ({"case": "text"}, "missing"),
        ({"case": {"status": "settled"}}, "invalid"),
        ({"case": _case(status="draft")}, "not settled"),
    ],
)
def test_a_missing_or_unusable_case_is_a_validation_error(tmp_path, params, message):
    ctx = _ctx(tmp_path, [(HYPOTHESIS_HYPOTHESES, HYPOTHESES)], params=params)
    with pytest.raises(StepError, match=message) as error:
        write_hypotheses(ctx, tmp_path / "out")
    assert error.value.code == "VALIDATION_ERROR"


PLAN = "# Plan\n\n## H3\n\nBoth lower bounds above zero.\n\n```\n# not a heading\n```\n"


def test_a_sent_back_plan_and_its_note_are_appended(tmp_path):
    feedback = [
        PipelineFeedback(source_stage_key="oversight", note=" Keep the H3 rule "),
        PipelineFeedback(source_stage_key="oversight", note="  "),
        PipelineFeedback(source_stage_key="oversight"),
    ]
    history = [
        (EXPERIMENT_DESIGN_EXP_PLAN, "# Older\n"),
        (HYPOTHESIS_HYPOTHESES, "not a plan"),
        (EXPERIMENT_DESIGN_EXP_PLAN, PLAN),
    ]
    ctx = _ctx(tmp_path, [(HYPOTHESIS_HYPOTHESES, HYPOTHESES)], feedback=feedback, history=history)
    text = write_hypotheses(ctx, tmp_path / "out").read_text(encoding="utf-8")
    assert "## Research lead send-back\n\n- Keep the H3 rule\n" in text
    assert text.count("send-back\n") == 1  # empty notes are skipped, one section
    assert "## Previous plan (sent back)\n\n### Plan\n\n#### H3\n\nBoth lower bounds" in text
    assert "```\n# not a heading\n```" in text and "Older" not in text
    assert text.endswith("```\n")


def test_without_feedback_or_history_the_output_is_unchanged(tmp_path):
    ctx = _ctx(tmp_path, [(HYPOTHESIS_HYPOTHESES, HYPOTHESES)])
    text = write_hypotheses(ctx, tmp_path / "out").read_text(encoding="utf-8")
    assert "send-back" not in text and "Previous plan" not in text
    assert "## H2: Second\n\n- **prediction:** > 0" in text
    assert 'points"}\n\n## Research case\n\n- **Problem:**' in text
    assert text.endswith("- **Design posture (intent):** confirmatory\n")  # the case ends the text


def test_an_unreadable_previous_plan_is_skipped_not_fatal(tmp_path):
    ctx = _ctx(
        tmp_path,
        [(HYPOTHESIS_HYPOTHESES, HYPOTHESES)],
        history=[(EXPERIMENT_DESIGN_EXP_PLAN, "# Plan\n")],
    )
    ctx.history[0].path.unlink()
    text = write_hypotheses(ctx, tmp_path / "out").read_text(encoding="utf-8")
    assert "Previous plan" not in text


# The shape the hypothesis stage publishes (hypotheses_document in logos_hypothesis).
QUANTIFIED = {
    "hypotheses": [
        {
            "id": "H1",
            "statement": "RRF with a rank constant of 60 beats BM25",
            "evidence_refs": ["c1"],
            **TYPED,
            "quantities": [
                {"name": "statement figure", "value": "60", "provenance": "source", "ref": "c1"},
                {
                    "name": "equivalence margin",
                    "value": "30,000",
                    "unit": "tokens",
                    "provenance": "chosen",
                    "why": "smallest budget gap worth acting on",
                },
            ],
        },
        {"id": "H2", "statement": "Second", **TYPED, "quantities": []},
    ]
}


def test_the_snapshot_lists_quantities_with_provenance(tmp_path):
    ctx = _ctx(tmp_path, [(HYPOTHESIS_HYPOTHESES, QUANTIFIED)])
    text = write_hypotheses(ctx, tmp_path / "out").read_text(encoding="utf-8")
    assert "### Quantities\n\n| Name | Value | Unit | Provenance | Source or reason |" in text
    assert "| statement figure | 60 |  | source | c1 |" in text
    assert "| equivalence margin | 30,000 | tokens | chosen | smallest budget gap" in text
    assert "**quantities:**" not in text
    assert text.count("### Quantities") == 1  # H2 has none


def test_quantity_values_follow_the_selection(tmp_path):
    ctx = _ctx(tmp_path, [(HYPOTHESIS_HYPOTHESES, QUANTIFIED)])
    assert quantity_values(ctx) == ["60", "30,000"]
    decisions = Decisions(actor="user", selection={SELECTION_HYPOTHESIS_IDS: ["H2"]})
    ctx = _ctx(tmp_path, [(HYPOTHESIS_HYPOTHESES, QUANTIFIED)], decisions=decisions)
    assert quantity_values(ctx) == []


def test_producer_quantities_reach_the_numbers_check(tmp_path):
    """Hypothesis output -> typed input -> run store -> the plan's numbers check."""
    ctx = _ctx(tmp_path, [(HYPOTHESIS_HYPOTHESES, QUANTIFIED)])
    source = write_hypotheses(ctx, tmp_path / "out")
    store = RunStore.create(tmp_path / "runs", [source], {}, {}, quantities=quantity_values(ctx))
    assert store.quantities() == ["60", "30,000"]
    assert store.valid(1)
    plan = "## Decision rule for H1\nStop at 30,000 tokens; use rank constant 60 and 777.\n"
    # The snapshot prose already carries the numbers; check the typed list on its own.
    found = unmatched_numbers(plan, [], [], store.quantities())
    assert found == {"rule": ["777"], "other": []}


def test_the_run_store_keeps_the_selected_hypotheses(tmp_path):
    ctx = _ctx(tmp_path, [(HYPOTHESIS_HYPOTHESES, QUANTIFIED)])
    source = write_hypotheses(ctx, tmp_path / "out")
    store = RunStore.create(
        tmp_path / "runs", [source], {}, {}, hypotheses=selected_hypotheses(ctx)
    )
    assert [h["id"] for h in store.hypotheses()] == ["H1", "H2"]
    assert store.valid(1)
    plain = RunStore.create(tmp_path / "runs2", [source], {}, {})
    assert plain.hypotheses() == []
