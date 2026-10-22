import json

import pytest

from logos_experiment_design.agents.tools import run_specialist
from logos_experiment_design.config import RunConfig
from logos_experiment_design.contracts import AgentOutput, WorkflowError
from tests.support.providers import Provider
from tests.support.stores import store_for


def test_question_without_choices_retries_twice_then_stops(tmp_path):
    bad = {"markdown": "Brief", "needs_input": True, "question": "Which population?"}
    provider = Provider([bad, bad, bad])
    store = store_for(tmp_path)
    with pytest.raises(WorkflowError, match="question"):
        run_specialist("framing", store, provider, RunConfig(), {}, [])


def test_question_preserves_explicit_default(tmp_path):
    provider = Provider(
        [
            {
                "markdown": "Brief",
                "needs_input": True,
                "question": "Which population?",
                "options": ["Adults", "Children", "Both"],
                "default": 3,
            }
        ]
    )
    output = run_specialist("framing", store_for(tmp_path), provider, RunConfig(), {}, [])
    assert output.default == 3


def test_missing_revision_response_is_honest_after_two_retries(tmp_path):
    body = {
        "markdown": "Revised",
        "responses": [
            {"finding_id": "F1-1", "outcome": "rebutted", "note": "Source fixes the comparison"}
        ],
    }
    provider = Provider([body, body, body])
    output = run_specialist(
        "revision",
        store_for(tmp_path),
        provider,
        RunConfig(),
        {"revision_findings": json.dumps([{"finding_id": "F1-1"}, {"finding_id": "F1-2"}])},
        [],
    )
    assert [(r.finding_id, r.outcome, r.note) for r in output.responses] == [
        ("F1-1", "rebutted", "Source fixes the comparison"),
        ("F1-2", "not_fixed", "no response from reviser"),
    ]


def test_revision_rebuttal_requires_grounds():
    valid = AgentOutput(
        markdown="Revised",
        responses=[
            {"finding_id": "F1-1", "outcome": "rebutted", "note": "Preserve confirmed intent"}
        ],
    )
    assert valid.responses[0].outcome == "rebutted"
    with pytest.raises(ValueError):
        AgentOutput(markdown="Revised", responses=[{"finding_id": "F1-1", "outcome": "rebutted"}])


def test_wire_revision_mapping_preserves_rebuttal(tmp_path):
    from logos_experiment_design.publication.findings import revision_response

    store = store_for(tmp_path)
    store.write(
        4,
        "revised_plan.json",
        json.dumps(
            {
                "responses": [
                    {
                        "finding_id": "F1-1",
                        "outcome": "rebutted",
                        "note": "Confirmed comparison retained",
                    }
                ]
            }
        ),
    )
    (item,) = revision_response(store)
    assert item.outcome == "rebutted"
    assert item.note == "Confirmed comparison retained"


def test_revision_feedback_names_unknown_and_repeated_finding_ids(tmp_path):
    response = {"finding_id": "F1-1", "outcome": "fixed", "note": "Added"}
    bad = {
        "markdown": "Revised",
        "responses": [response, response, response | {"finding_id": "F1"}],
    }
    good = {"markdown": "Revised", "responses": [response]}
    provider = Provider([bad, good])
    run_specialist(
        "revision",
        store_for(tmp_path),
        provider,
        RunConfig(),
        {"revision_findings": json.dumps([{"finding_id": "F1-1"}])},
        [],
    )
    feedback = json.dumps(provider.inputs[-1], ensure_ascii=False)
    assert "unknown finding_id: F1" in feedback
    assert "repeated finding_id: F1-1" in feedback


def _quoted_ref(store):
    import hashlib

    name = next(iter(store.sources()))
    span = "compare two measurements"
    return name, span, "source:" + hashlib.sha256((name + span).encode()).hexdigest()


def _finding(id, ref=None, category="statistics"):
    return {
        "id": id,
        "severity": "MAJOR",
        "category": category,
        "issue": "Issue " + id,
        "consequence": "c",
        "suggestion": "s",
        "evidence_refs": [ref] if ref else [],
    }


def test_unknown_refs_are_kept_marked_and_recorded_never_silently_stripped(tmp_path):
    from tests.support.providers import Scripted

    store = store_for(tmp_path)
    bogus = "source:" + "c" * 32
    submit = ("submit", {"markdown": "Review", "findings": [_finding("F1", bogus)]})
    # The first submit gets the correction; the second is accepted with the finding kept.
    output = run_specialist("skeptic", store, Scripted([[submit], [submit]]), RunConfig(), {}, [])
    (finding,) = output.findings
    assert (finding.severity, finding.kind, finding.evidence_refs) == (
        "MAJOR",
        "needs_evidence",
        [],
    )
    assert finding.issue.startswith("[evidence refs not accepted: source:cccc")
    (event,) = [e["data"] for e in store.events() if e["kind"] == "evidence.checked"]
    assert event["findings"][0]["unknown_refs"] == [bogus]


def test_a_resumed_reviewer_keeps_its_one_unknown_ref_correction(tmp_path):
    import asyncio

    from logos_engine import RunInterrupted
    from logos_engine.host import DirectoryLogStore

    from tests.support.providers import Scripted

    class PausingCtx:
        """A run that is paused right after the first tool result."""

        engine_key = "experiment_design"

        def __init__(self, cfg, pause):
            self.usage, self.budget, self.pause = cfg.usage, cfg.budget, pause

        def emit(self, activity_type, payload, summary=None):
            if self.pause and activity_type.endswith("agent.tool"):
                self.pause = False
                raise RunInterrupted("paused")

        def checkpoint(self):
            pass

        def agent_logs(self):
            return DirectoryLogStore(tmp_path / "logs")

        def _blocking(self, call):
            return asyncio.run(call)

    store = store_for(tmp_path)
    bogus = "source:" + "c" * 32
    submit = ("submit", {"markdown": "Review", "findings": [_finding("F1", bogus)]})
    cfg = RunConfig()
    with pytest.raises(RunInterrupted):  # the first submit was rejected, then the run paused
        run_specialist(
            "skeptic", store, Scripted([[submit]]), cfg, {}, [], ctx=PausingCtx(cfg, True)
        )
    cfg = RunConfig()
    again = Scripted([[submit]])
    output = run_specialist("skeptic", store, again, cfg, {}, [], ctx=PausingCtx(cfg, False))
    assert output.findings[0].kind == "needs_evidence" and len(again.inputs) == 1


def test_reviewer_major_needs_a_valid_ref_unless_it_is_an_integrity_defect(tmp_path):
    from tests.support.providers import Scripted

    store = store_for(tmp_path)
    name, span, ref = _quoted_ref(store)
    findings = [_finding("F1", ref), _finding("F2"), _finding("F3", category="control")]
    turns = [
        [("source", {"name": name, "span": span})],
        [("submit", {"markdown": "Review", "findings": findings})],
    ]
    output = run_specialist("skeptic", store, Scripted(turns), RunConfig(), {}, [])
    assert [f.kind for f in output.findings] == ["fix", "needs_evidence", "fix"]
    assert output.findings[0].evidence_refs == [ref]


def test_a_submit_on_the_turn_that_passes_the_token_ceiling_is_kept(tmp_path):
    """Live: the designer's plan arrived on the turn past the ceiling and the run had no plan."""
    from tests.support.providers import Scripted

    turns = [[("submit", {"markdown": "Plan"})]]
    cfg = RunConfig(task_max_tokens=4)  # one scripted turn costs 5 tokens
    output = run_specialist("design", store_for(tmp_path), Scripted(turns), cfg, {}, [])
    assert output.markdown == "Plan"


def test_a_turn_past_the_ceiling_without_a_submit_still_ends_the_task(tmp_path):
    from tests.support.providers import Scripted

    turns = [[("search", {"query": "x"})], [("submit", {"markdown": "Plan"})]]
    cfg = RunConfig(task_max_tokens=4)
    with pytest.raises(WorkflowError, match="budget"):
        run_specialist("design", store_for(tmp_path), Scripted(turns), cfg, {"a": "x"}, [])


def test_a_drafting_read_of_a_document_given_up_front_returns_no_second_copy(tmp_path):
    from tests.support.providers import Scripted

    workspace = {"card": "line one\nline two", "other": "o"}
    turns = [
        [("read", {"names": ["card"]}), ("read", {"name": "other"})],
        [("submit", {"markdown": "Plan"})],
    ]
    provider = Scripted(turns)
    run_specialist("design", store_for(tmp_path), provider, RunConfig(), workspace, ["card"])
    results = [m for m in provider.inputs[1] if m.get("role") == "tool"]
    assert "Full text is in required_documents" in results[0]["content"]
    assert "line one" not in results[0]["content"] and '"o"' not in results[0]["content"]
    assert "1: o" in results[1]["content"]


def test_the_calculate_tool_lists_only_the_calculators_of_the_pack(tmp_path):
    """Live: a designer guessed ``independent_means`` and the plan had no computed MDE."""
    from logos_experiment_design.packs import load_pack
    from tests.support.providers import Scripted

    pack = load_pack(None, role="analysis")
    provider = Scripted([[("submit", {"markdown": "Plan"})]])
    run_specialist("design", store_for(tmp_path), provider, RunConfig(), {}, [], pack=pack)
    (calculate,) = [t for t in provider.tools[0] if t["function"]["name"] == "calculate"]
    enum = calculate["function"]["parameters"]["properties"]["calculator_id"]["enum"]
    assert enum == sorted(pack.calculators) and "mde_two_groups" in enum
