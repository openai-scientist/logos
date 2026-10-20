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

from logos_experiment_design.inputs import quantity_values, write_hypotheses
from logos_experiment_design.persistence.store import RunStore
from logos_experiment_design.workflow.plan_rules import unmatched_numbers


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
    return SimpleNamespace(inputs=inputs, history=old, params=params or {}, request=request)


HYPOTHESES = {
    "hypotheses": [
        {"id": "H1", "statement": "First", "evidence_refs": ["c1"], "predictions": ["p1", "p2"]},
        {"id": "H2", "statement": "Second"},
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
                "anchor": {"locator": "hypothesis:H2"},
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
        params={"guidance": ["Use two seeds"]},
    )
    text = write_hypotheses(ctx, tmp_path / "out").read_text(encoding="utf-8")
    assert "## Known issues from hypothesis review" in text
    assert "[F1] (blocking) item:H1: Not falsifiable" in text and "F2" not in text
    assert text.endswith("## Research lead brief\n\n- Use two seeds\n")
    bad = _ctx(tmp_path, [(HYPOTHESIS_HYPOTHESES, HYPOTHESES)], params={"guidance": "no"})
    with pytest.raises(StepError):
        write_hypotheses(bad, tmp_path / "out2")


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
    assert text.endswith("- **predictions:** \n  - p1\n  - p2\n\n## H2: Second\n")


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
        {"id": "H2", "statement": "Second", "quantities": []},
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
