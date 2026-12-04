"""Finding pages preserve the typed finding, evidence and research-tree state."""

from __future__ import annotations

from types import SimpleNamespace

from logos_contract.handoff_finding import (
    FindingAnswer,
    FindingLimit,
    FindingPremise,
    FindingProvenance,
    ResearchFinding,
)

from logos_execution.report import finding_md


def _finding(**changes) -> ResearchFinding:
    answer = FindingAnswer(
        premise="the planned analysis",
        columns=["exposure", "outcome"],
        experiment_id="H1-main",
        verdict="supported",
        claim="association",
        estimate=0.8,
        ci_low=0.4,
        ci_high=1.2,
        ci90_low=0.5,
        ci90_high=1.1,
        unit="outcome units per one unit of exposure",
        rows=100,
        selected=True,
    )
    fields = dict(
        hypothesis_id="hypothesis",
        question="Does exposure change outcome?",
        question_by="researcher",
        claim="supported",
        codes=["none"],
        claim_kind="associates",
        answers=[answer],
        premises=[
            FindingPremise(
                kind="adjustment_set",
                subject="hypothesis",
                value=["age"],
                state="confirmed",
                by="code",
            ),
            FindingPremise(
                kind="rows_kept",
                subject="rows",
                value={"population": [{"variable": "site", "levels": ["north", "south"]}]},
                state="standing",
                by="researcher",
            ),
        ],
        limits=[
            FindingLimit(
                text="{'requirement': 'a pre-registered margin', 'why': 'claim_limit'}",
                source="plan",
            ),
            FindingLimit(text="a plain table limit", source="table"),
            FindingLimit(text="not shown in the claim", source="claim", changes_claim=True),
        ],
        provenance=FindingProvenance(programs=[], computations="agreed"),
        decided_by=["question kind associates: researcher", "open confounder on age: model"],
        reading={
            "answer": {"text": "The estimate is {{estimate}} units."},
            "size": {"text": "The interval is {{interval}}."},
            "explanations": [{"statement": "The adjusted estimate remains positive."}],
            "would_change": {"text": "A larger sample would help.", "next_study": "repeat it"},
        },
    )
    fields.update(changes)
    return ResearchFinding(**fields)


def _bundle(finding: ResearchFinding, *, tree=None) -> dict:
    return {
        "findings": [finding.model_dump(mode="json")],
        "decisions": [],
        "verdicts": [
            {
                "hypothesis_id": "hypothesis",
                "experiment_id": "H1-main",
                "assessment": {"reason": "open: an unmeasured cause; open: reverse order"},
            }
        ],
        "replication_package": {
            "programs": [{"program": {"experiment_id": "H1-main", "sesoi": 0.5}}]
        },
        "claim_acceptances": [
            {"hypothesis_id": "hypothesis", "teach_back": "I read the association."}
        ],
        "interpretation": {
            "facts": [
                {"key": "estimate", "value": 0.8},
                {"key": "interval", "value": "0.4 to 1.2"},
            ]
        },
        **({"research_tree": tree} if tree is not None else {}),
    }


def test_the_finding_page_renders_typed_answer_limits_reading_and_open_rivals():
    text = finding_md.finding_markdown(_bundle(_finding()))

    assert text is not None
    assert "hypothesis" in text
    assert "0.8" in text and "0.4" in text and "1.2" in text
    assert "a pre-registered margin" in text
    assert "The adjusted estimate remains positive." in text
    assert "I read the association." in text


def test_the_finding_page_lists_kept_and_lost_tree_nodes_and_limits_the_list():
    tree = {
        "rows": {"part": "all", "n": 20},
        "counts": {"tried": 12, "good": 9, "buggy": 3, "chosen": 1},
        "multiplicity": {"tests": 2},
        "nodes": [{"node_id": f"good-{i}", "status": "good", "line": f"good {i}"} for i in range(9)]
        + [
            {"node_id": f"bad-{i}", "status": "buggy", "reason_code": "no_runner"} for i in range(2)
        ],
    }
    text = finding_md.finding_markdown(_bundle(_finding(), tree=tree), "vi")

    assert text is not None
    assert "good 0" in text and "good 7" in text
    assert "good 8" not in text
    assert "no runner" in text
    assert "2" in text


def test_the_finding_helpers_format_values_codes_and_missing_marks():
    assert finding_md._n(None) == "not computed"
    assert finding_md._n(12.3456) == "12.3"
    assert finding_md._n(1200.0) == "1,200"
    assert finding_md._n("not a number") == "not a number"
    assert finding_md._value(["a", "b"], "en") == "a, b"
    assert finding_md._value([], "en") == "none"
    assert finding_md._value({"population": []}, "en") == "all rows of the confirmation part"
    assert finding_md._limit(
        "{'requirement': 'two arms', 'column': 'group', 'why': 'small_cell'}", "en"
    )
    assert finding_md._limit("plain", "en") == "plain"
    assert finding_md._coded("small_cell and unchanged") == "small cell and unchanged"
    assert finding_md._filled("Value {{x}} and {{missing}}", {"x": 2.5}, "en") == "Value 2.5 and ?"
    assert finding_md._decided_words("assignment at random: lottery", "en")
    assert finding_md._decided_words("open confounder on age: a concern", "en")
    assert finding_md._decided_words("unstructured text", "en") == "unstructured text"
    assert finding_md.finding_markdown({}) is None
    assert finding_md.finding_markdown({"research_tree": {"nodes": [], "counts": {}}}) is not None


def test_the_finding_page_uses_interval_place_and_empty_finding_reading_paths():
    answer = SimpleNamespace(estimate=0.0, ci_low=None, ci_high=None)
    assert finding_md._place(answer, 0.5, "vi") == ""
    answer = SimpleNamespace(estimate=0.0, ci_low=-0.1, ci_high=0.1)
    assert finding_md._place(answer, 0.0, "vi")
    finding = _finding(reading=None, limits=[])
    text = finding_md.finding_markdown(_bundle(finding))
    assert "How a model reads" not in text
