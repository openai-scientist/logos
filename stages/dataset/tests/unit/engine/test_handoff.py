"""The prelude's refusals and what the review step publishes."""

from __future__ import annotations

import copy

from logos_contract.handoff import DatasetSnapshot, Fitness
from logos_engine.answering import under_answer
from logos_engine.harness import bound_workspace
from logos_engine.testing.gate import answered

from logos_dataset import derived, handoff, items
from logos_dataset.tools.fitness import accepted_at_the_end, end_of_stage_lines
from logos_dataset.workspace import put
from tests.support import as_researcher, asks, call, mapped, one_check, prepared


def test_the_snapshot_validates_and_hides_small_counts(tmp_path):
    ctx, ws = prepared(tmp_path, settings={"min_cell": 10})
    mapped(ctx, ws)
    one_check(
        ctx,
        ws,
        kind="range",
        columns=["Pay"],
        params={"max": 1_000_000},
        source_mark="model",
    )
    snapshot = handoff.build_snapshot(ws)
    assert DatasetSnapshot.model_validate(snapshot.model_dump(mode="json"))
    run = next(c for c in snapshot.model_dump(mode="json")["data_checks"] if c["id"] == "range:Pay")
    assert run["run"]["failing"] is None and run["run"]["above"] is None


def test_the_snapshot_states_the_limits_of_the_whole_table_from_the_verdict(tmp_path):
    ctx, ws = prepared(tmp_path)
    assert handoff.build_snapshot(ws).table_limits == []  # no verdict yet, so nothing to state
    mapped(ctx, ws)
    _attributes(ctx, ws)
    reasons = derived.verdict(ws)[1]
    assert reasons and handoff.build_snapshot(ws).table_limits == reasons


def _attributes(ctx, ws, sampling="self_selected"):
    call(
        ctx,
        ws,
        "set_source_attributes",
        measurement="self_report",
        design="cross_section",
        sampling=sampling,
        source="model",
    )


def test_the_researcher_accepting_at_the_end_of_the_stage_is_what_the_card_records(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    _attributes(ctx, ws)
    put(ws, "sources", [{**s, "tentative": True} for s in ws.get("sources")])
    assert "not accepted" in handoff.build_data_card_markdown(ws)
    assert {s["tentative"] for s in handoff.build_snapshot(ws).sources} == {True}
    answered(
        ws._ctx, option_id="accept", label="accept", text="", by="researcher", gate_id="accept"
    )
    with bound_workspace(ws), under_answer("gate:accept"):
        accepted_at_the_end(ws)
    assert "(accepted by the researcher)" in handoff.build_data_card_markdown(ws)
    assert {s["tentative"] for s in handoff.build_snapshot(ws).sources} == {False}
    _outcome_gap(ctx, ws)  # a verdict that changed afterwards was not the one accepted
    assert "(accepted by" not in handoff.build_data_card_markdown(ws)


def test_the_end_of_the_stage_names_the_unconfirmed_pair_and_accepting_confirms_it(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    _attributes(ctx, ws)
    with bound_workspace(ws):
        shown = "\n".join(end_of_stage_lines(ws))
        assert "RemoteWork measures the exposure" in shown
        answered(
            ws._ctx, option_id="accept", label="accept", text="", by="researcher", gate_id="accept"
        )
        with under_answer("gate:accept"):
            accepted_at_the_end(ws)
    assert {r["coverage_by"] for r in ws.get("question_map")} == {"researcher"}
    with bound_workspace(ws):
        assert "have not confirmed this yet" not in "\n".join(end_of_stage_lines(ws))


def _outcome_gap(ctx, ws):
    """The researcher approved a map whose outcome no column covers: the table is not fit."""
    with as_researcher():
        asks(ws, "How does resting blood pressure relate to job satisfaction?")
        call(
            ctx,
            ws,
            "map_question",
            question="How does resting blood pressure relate to job satisfaction?",
            requirements=[
                {"label": "exposure", "kind": "exposure", "columns": ["Pay"], "coverage": "exact"},
                {"label": "outcome", "kind": "outcome", "columns": [], "coverage": "gap"},
            ],
        )


def test_a_verdict_accepted_before_a_change_is_not_published_as_accepted(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    _attributes(ctx, ws)
    with as_researcher():
        call(ctx, ws, "accept_fitness")
    accepted = handoff.build_snapshot(ws).table_limits
    assert accepted and "(accepted by the researcher)" in handoff.build_data_card_markdown(ws)
    _outcome_gap(ctx, ws)
    kind, reasons, _ = derived.verdict(ws)
    assert kind is Fitness.not_fit
    assert handoff.build_snapshot(ws).table_limits == reasons != accepted
    text = handoff.build_data_card_markdown(ws)
    assert "Verdict: not fit for the question (not accepted)" in text
    assert "(accepted by" not in text and "verdict accepted by" not in text
    assert "has not been accepted by the researcher" in text


def _with_summary(ws, column: str, **summary) -> None:
    card = copy.deepcopy(ws.get("data_card"))
    next(v for v in card["variables"] if v["name"] == column)["summary"].update(summary)
    put(ws, "data_card", card)


def test_the_published_card_carries_the_split_the_run_uses(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    stored = ws.get("split")
    sha = next(s["sha256"] for s in ws.get("sources") if s["id"] == "primary")
    built = handoff.build_data_card(ws)["split"]
    assert built["mask_sha256"] == stored["mask_digest"]
    assert built["seed"] == int(sha[:8], 16)
    assert built["n_confirmation"] == stored["parts"]["confirmation"]
    assert built["method"] == stored["method"]
    # the prelude's draft of the split digests another mask, which no later stage uses
    assert ws.get("data_card")["split"]["mask_sha256"] != built["mask_sha256"]


def test_a_small_count_of_empty_cells_is_withheld_on_the_card(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    rows = ws.get("data_card")["n_rows"]
    _with_summary(ws, "Pay", n_missing=3, n_valid=rows - 3)
    built = next(v for v in handoff.build_data_card(ws)["variables"] if v["name"] == "Pay")
    assert built["summary"]["n_missing"] is None and built["summary"]["n_valid"] is None
    line = next(x for x in handoff.build_data_card_markdown(ws).splitlines() if "| Pay |" in x)
    assert line.count("withheld") == 2 and "| 3 " not in line and str(rows - 3) not in line
    assert items.check_disclosure(ws).ok
    assert ws.get("data_card")["variables"]  # the workspace keeps what the code reads


def test_unconfirmed_source_attributes_read_as_the_agents_guess_with_a_gap(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    _attributes(ctx, ws, sampling="census")
    text = handoff.build_data_card_markdown(ws)
    assert "Sampling: not confirmed" in text and "Sampling: census" not in text
    assert any("not confirmed" in g for g in handoff.build_data_card(ws)["gaps"])
    with as_researcher():
        call(ctx, ws, "set_provenance")  # the one question about the source confirms them
    text = handoff.build_data_card_markdown(ws)
    assert "Sampling: every unit of the group (confirmed by the researcher)" in text
    assert not any("not confirmed" in g for g in handoff.build_data_card(ws)["gaps"])
    stated = text.split("## Source attributes")[1].split("\n## ")[0]
    assert "not confirmed" not in stated
    # the one question confirms the attributes, not a kind of data nobody stated: an upload says
    # nothing of it
    assert handoff.build_snapshot(ws).origin["states"]["data_kind"] == "unknown"


def _signals(ws):
    return [s for s in ws.get("signals") or [] if s["kind"] == "dataset_fitness"]


def test_a_not_fit_verdict_raises_its_signal_at_the_end_though_it_was_never_accepted(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    _outcome_gap(ctx, ws)
    _attributes(ctx, ws)
    assert derived.verdict(ws)[0] is Fitness.not_fit and ws.get("fitness") is None
    assert _signals(ws) == []
    handoff.build_final_card(ws)
    (signal,) = _signals(ws)
    assert signal["status"] == "open" and "no column covers the outcome" in signal["detail"]
    assert ctx.files["signals.json"]
    handoff.build_final_card(ws)
    assert len(_signals(ws)) == 1


def test_the_snapshot_carries_every_answer_of_the_researcher_the_unknown_ones_too(tmp_path):
    """What the researcher answered at a gate, "unknown" included, and the whole list of points the
    stage review showed travel in the hand-off; an answer the agent gave in their place does not."""
    from logos_engine.harness import DecisionEntry
    from logos_engine.harness.contract import Workspace
    from logos_engine.harness.journal import HarnessState, Journal
    from logos_engine.harness.stage_review import STAGE_REVIEW_POINTS

    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)

    def entry(chosen, by, gate_id, proposal, typed=""):
        return DecisionEntry(
            action="dataset.confirm_timing",
            level="must_ask",
            policy_version="v",
            actor="user",
            presence="present",
            args_digest="d",
            outcome="done",
            proposal=proposal,
            options=["Timing unknown", "Need the documents"],
            chosen=chosen,
            typed=typed,
            answered_by=by,
            gate_id=gate_id,
        )

    entries = [
        entry(
            "timing_unknown", "researcher", "ask_user-4", "When was the flag set?\nRecommended: x"
        ),
        entry("timing_unknown", "agent", "", "Which gaps?"),
    ]
    versions = {n: ws.versions(n) for n in ws.names()}
    versions[STAGE_REVIEW_POINTS] = [["first point", "second point"]]
    state = HarnessState(versions=versions, entries=entries)
    held = Workspace(ctx, Journal(ctx, state, persist=False))  # type: ignore[arg-type]

    snapshot = handoff.build_snapshot(held).model_dump(mode="json")

    assert snapshot["researcher_answers"] == [
        {
            "stage": "dataset",
            "action": "dataset.confirm_timing",
            "gate_id": "ask_user-4",
            "asked": "When was the flag set?",
            "options": ["Timing unknown", "Need the documents"],
            "chosen": "timing_unknown",
        }
    ]
    assert snapshot["review_points"] == ["first point", "second point"]
    # positive control: a run that asked nothing leaves both out, and its hash is unchanged
    assert "researcher_answers" not in handoff.build_snapshot(ws).model_dump(mode="json")
